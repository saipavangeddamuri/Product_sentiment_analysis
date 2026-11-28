"""Streamlit web application for Product Sentiment Analysis.

Integrates directly with the pre-trained Scikit-learn pipeline
(``sentiment_pipeline.joblib``), inference module (``predict.py``), and model
metadata (``model_metadata.json``), with single-review explainability, batch CSV
scoring, trend charts, word cloud analysis, and a clear analytics dashboard.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

import altair as alt
import pandas as pd
import streamlit as st

try:
    from wordcloud import STOPWORDS as WC_STOPWORDS, WordCloud
except ImportError:  # pragma: no cover - optional dependency fallback
    WC_STOPWORDS = set()
    WordCloud = None  # type: ignore[assignment,misc]

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = (
    APP_DIR
    if (APP_DIR / "predict.py").exists() and (APP_DIR / "sentiment_pipeline.joblib").exists()
    else APP_DIR.parent / "model"
)
if MODEL_DIR.exists() and str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

PIPELINE_PATH = MODEL_DIR / "sentiment_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

DATASET_CANDIDATES = (
    APP_DIR / "processed data" / "cleaned_reviews.csv.gz",
    APP_DIR / "processed data" / "cleaned_reviews.csv",
    APP_DIR / "cleaned_reviews.csv.gz",
    APP_DIR.parent / "Data" / "processed data" / "cleaned_reviews.csv.gz",
    APP_DIR.parent / "Data" / "processed data" / "cleaned_reviews.csv",
)
DATASET_PATH = next((p for p in DATASET_CANDIDATES if p.exists()), DATASET_CANDIDATES[0])

_PREDICT_IMPORT_ERROR: Exception | None = None
_predict_module: Any = None
try:
    import predict as _imported_predict
except ImportError as exc:  # pragma: no cover - surfaced in UI
    _PREDICT_IMPORT_ERROR = exc
else:
    _predict_module = _imported_predict


def _require_predict() -> Any:
    """Return the loaded predict module or raise an actionable ImportError."""
    if _PREDICT_IMPORT_ERROR is not None or _predict_module is None:
        raise ImportError(
            "Unable to import 'predict.py' or its ML dependencies "
            f"({_PREDICT_IMPORT_ERROR}). Verify that 'predict.py' is in '{MODEL_DIR}' "
            "and all packages in requirements.txt are installed."
        )
    return _predict_module


BadgeColor = Literal[
    "red", "orange", "yellow", "blue", "green", "violet", "gray", "grey", "primary"
]


class SentimentStyle(TypedDict):
    display: str
    badge_color: BadgeColor
    icon: str
    hex: str
    colormap: str
    description: str


SENTIMENT_STYLES: dict[str, SentimentStyle] = {
    "positive": {
        "display": "Positive",
        "badge_color": "green",
        "icon": ":material/sentiment_satisfied:",
        "hex": "#059669",
        "colormap": "Greens",
        "description": "The trained model classifies this review as expressing positive customer sentiment.",
    },
    "neutral": {
        "display": "Neutral",
        "badge_color": "blue",
        "icon": ":material/sentiment_neutral:",
        "hex": "#2563EB",
        "colormap": "Blues",
        "description": "The trained model classifies this review as expressing neutral or mixed sentiment.",
    },
    "negative": {
        "display": "Negative",
        "badge_color": "red",
        "icon": ":material/sentiment_dissatisfied:",
        "hex": "#DC2626",
        "colormap": "Reds",
        "description": "The trained model classifies this review as expressing negative customer sentiment.",
    },
}

DEFAULT_SENTIMENT_STYLE: SentimentStyle = {
    "display": "Unknown",
    "badge_color": "gray",
    "icon": ":material/label:",
    "hex": "#64748B",
    "colormap": "viridis",
    "description": "Predicted sentiment label returned by the trained model.",
}

BASE_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
    "same", "she", "should", "so", "some", "such", "t", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves",
    "im", "ive", "id", "dont", "didnt", "doesnt", "wasnt", "werent", "isnt", "cant",
    "couldnt", "wouldnt", "shouldnt", "wont", "also", "really", "would", "one", "get",
    "got", "like", "ordered", "bought", "wear", "wearing",
}
STOPWORDS_SET = BASE_STOPWORDS | {str(w).lower() for w in WC_STOPWORDS}

EXAMPLE_REVIEWS: dict[str, tuple[str, str]] = {
    "Positive sample": (
        "Soft fabric and great fit",
        "Love this dress! The fabric feels super soft, the stitching is well made, and it fits true to size.",
    ),
    "Mixed / neutral sample": (
        "Cute look, tricky fit",
        "The color and pattern are pretty, however the material feels thin and the waist runs a bit tight.",
    ),
    "Negative sample": (
        "Disappointing quality",
        "Cheap scratchy fabric and poor construction. It shrunk and ripped after one wash, returning it immediately.",
    ),
}


def _supports_param(func: Any, param_name: str) -> bool:
    """Return True if a Streamlit command supports the given keyword argument."""
    try:
        return param_name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def get_sentiment_style(label: str) -> SentimentStyle:
    """Return consistent visual styling metadata for a predicted sentiment label."""
    normalized = str(label).strip().lower()
    if normalized in SENTIMENT_STYLES:
        return SENTIMENT_STYLES[normalized]
    return {
        "display": normalized.capitalize() if normalized else "Unknown",
        "badge_color": DEFAULT_SENTIMENT_STYLE["badge_color"],
        "icon": DEFAULT_SENTIMENT_STYLE["icon"],
        "hex": DEFAULT_SENTIMENT_STYLE["hex"],
        "colormap": DEFAULT_SENTIMENT_STYLE["colormap"],
        "description": DEFAULT_SENTIMENT_STYLE["description"],
    }


@st.cache_resource(show_spinner="Loading sentiment analysis model...")
def load_model_bundle(pipeline_path_str: str, metadata_path_str: str) -> dict[str, Any]:
    """Load and cache the pre-trained model pipeline and metadata once per server."""
    predict_mod = _require_predict()

    pipeline_path = Path(pipeline_path_str)
    metadata_path = Path(metadata_path_str)

    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{pipeline_path}'. "
            "Ensure 'sentiment_pipeline.joblib' exists in the model directory."
        )

    pipeline = predict_mod.load_pipeline(pipeline_path)

    metadata: dict[str, Any] = {}
    metadata_warning: str | None = None
    if metadata_path.exists():
        try:
            metadata = predict_mod.load_metadata(metadata_path)
        except (json.JSONDecodeError, OSError) as exc:
            metadata_warning = f"Could not parse '{metadata_path.name}': {exc}"
    else:
        metadata_warning = (
            f"Metadata file '{metadata_path.name}' was not found; using pipeline defaults."
        )

    pipeline_classes = [str(c).strip().lower() for c in getattr(pipeline, "classes_", ())]
    raw_labels = metadata.get("supported_labels") or pipeline_classes or list(predict_mod.VALID_LABELS)
    supported_labels = [str(lbl).strip().lower() for lbl in raw_labels]

    return {
        "pipeline": pipeline,
        "metadata": metadata,
        "metadata_warning": metadata_warning,
        "supports_confidence": hasattr(pipeline, "predict_proba"),
        "supported_labels": supported_labels,
        "input_configuration": metadata.get("input_configuration", "title_and_review"),
    }


@st.cache_data(show_spinner="Loading review dataset...")
def load_reference_dataset(dataset_path_str: str) -> pd.DataFrame:
    """Load the project's cleaned product review dataset for dashboard exploration."""
    df = pd.read_csv(dataset_path_str)
    if "Sentiment" in df.columns:
        df["Sentiment"] = df["Sentiment"].astype(str).str.strip().str.lower()
    if "Department Name" in df.columns:
        df["Department Name"] = df["Department Name"].fillna("Unspecified")
    if "Age" in df.columns:
        bins = [17, 24, 34, 44, 54, 64, 120]
        labels = ["18–24", "25–34", "35–44", "45–54", "55–64", "65+"]
        df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels)
    return df


@st.cache_data(max_entries=32)
def compute_word_frequencies(
    texts: tuple[str, ...],
    max_words: int = 100,
) -> dict[str, int]:
    """Count normalized non-stopword tokens across a tuple of review strings."""
    counts: Counter[str] = Counter()
    token_pattern = re.compile(r"\b[a-zA-Z][a-zA-Z']{2,}\b")
    for text in texts:
        if not isinstance(text, str):
            continue
        for raw_token in token_pattern.findall(text.lower()):
            token = raw_token.strip("'")
            if len(token) >= 3 and token not in STOPWORDS_SET:
                counts[token] += 1
    return dict(counts.most_common(max_words))


@st.cache_data(max_entries=24)
def build_wordcloud_image(
    freq_items: tuple[tuple[str, int], ...],
    colormap: str,
    is_dark: bool,
) -> Any:
    """Generate a cached WordCloud RGB numpy array from precomputed token counts."""
    if WordCloud is None or not freq_items:
        return None
    freq_map = dict(freq_items)
    bg_color = "#0B1120" if is_dark else "#FFFFFF"
    wc = WordCloud(
        width=900,
        height=440,
        background_color=bg_color,
        colormap=colormap,
        max_words=100,
        prefer_horizontal=0.85,
        random_state=42,
        collocations=False,
    ).generate_from_frequencies(freq_map)
    return wc.to_array()


def explain_prediction(
    pipeline: Any,
    prepared_text: str,
    predicted_label: str,
    top_k: int = 6,
) -> dict[str, Any]:
    """Inspect read-only TF-IDF + linear model feature weights for one input string."""
    named_steps = getattr(pipeline, "named_steps", {})
    vec = named_steps.get("tfidf")
    clf = named_steps.get("classifier")
    if vec is None or clf is None or not hasattr(clf, "coef_") or not hasattr(clf, "classes_"):
        return {"supported": False, "matched_terms": 0, "drivers": []}

    classes = [str(c).strip().lower() for c in clf.classes_]
    target_key = str(predicted_label).strip().lower()
    if target_key not in classes:
        return {"supported": False, "matched_terms": 0, "drivers": []}

    matrix = vec.transform([prepared_text])
    nonzero_indices = matrix.nonzero()[1]
    if len(nonzero_indices) == 0:
        return {"supported": True, "matched_terms": 0, "drivers": []}

    feature_names = vec.get_feature_names_out()
    class_idx = classes.index(target_key)
    coefs = clf.coef_[class_idx]

    drivers: list[dict[str, Any]] = []
    for col_idx in nonzero_indices:
        weight = float(matrix[0, col_idx] * coefs[col_idx])
        drivers.append({"term": str(feature_names[col_idx]), "contribution": weight})

    drivers.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)
    return {
        "supported": True,
        "matched_terms": int(len(nonzero_indices)),
        "drivers": drivers[:top_k],
    }


def init_session_state() -> None:
    """Initialize all Streamlit session state keys in a single location."""
    st.session_state.setdefault("single_title", "")
    st.session_state.setdefault("single_review", "")
    st.session_state.setdefault("single_result", None)
    st.session_state.setdefault("single_validation_error", None)
    st.session_state.setdefault("single_prediction_error", None)
    st.session_state.setdefault("analysis_history", [])
    st.session_state.setdefault("batch_result_df", None)
    st.session_state.setdefault("batch_meta", {})
    st.session_state.setdefault("batch_error", None)
    st.session_state.setdefault("batch_file_signature", None)
    st.session_state.setdefault("dashboard_sentiment_filter", None)
    st.session_state.setdefault("dashboard_dept_filter", None)


def clear_single_analysis() -> None:
    """Reset the single-review inputs and prediction result."""
    st.session_state["single_title"] = ""
    st.session_state["single_review"] = ""
    st.session_state["single_result"] = None
    st.session_state["single_validation_error"] = None
    st.session_state["single_prediction_error"] = None


def load_example_into_inputs(example_key: str) -> None:
    """Populate the single-review inputs with a sample review for live scoring."""
    title_val, review_val = EXAMPLE_REVIEWS[example_key]
    st.session_state["single_title"] = title_val
    st.session_state["single_review"] = review_val
    st.session_state["single_validation_error"] = None
    st.session_state["single_prediction_error"] = None


def clear_batch_analysis() -> None:
    """Clear previously computed batch analysis results."""
    st.session_state["batch_result_df"] = None
    st.session_state["batch_meta"] = {}
    st.session_state["batch_error"] = None


def clear_dashboard_state(
    default_labels: list[str] | None = None,
    default_source: str | None = None,
) -> None:
    """Clear live session prediction history, batch results, and dashboard filters."""
    st.session_state["analysis_history"] = []
    st.session_state["single_result"] = None
    st.session_state["single_validation_error"] = None
    st.session_state["single_prediction_error"] = None
    clear_batch_analysis()
    if default_labels is not None:
        st.session_state["dashboard_sentiment_filter"] = list(default_labels)
    else:
        st.session_state["dashboard_sentiment_filter"] = None
    st.session_state["dashboard_dept_filter"] = None
    if default_source is not None:
        st.session_state["dashboard_source"] = default_source
    st.session_state["dashboard_cleared_notice"] = True


def detect_preferred_column(columns: list[str], candidates: tuple[str, ...]) -> int:
    """Find the index of the first matching column name (case-insensitive)."""
    lowered = {col.strip().lower(): idx for idx, col in enumerate(columns)}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return 0


def read_csv_safely(uploaded_file: Any) -> pd.DataFrame:
    """Decode an uploaded CSV file with UTF-8 and Latin-1 fallback."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("The uploaded CSV file is empty.")
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode the CSV file as UTF-8 or Latin-1 text.")


def render_sidebar(bundle: dict[str, Any] | None, load_error: Exception | None) -> None:
    """Render sidebar model status, metadata summary, and quick guidance."""
    with st.sidebar:
        st.subheader(":material/memory: Model Status")
        if load_error is not None or bundle is None:
            st.badge("Model Unavailable", icon=":material/error:", color="red")
            st.caption("Resolve the loading error shown in the main workspace to enable predictions.")
            return

        st.badge("Model Ready", icon=":material/check_circle:", color="green")
        metadata = bundle["metadata"]
        input_cfg = bundle["input_configuration"]
        labels_display = ", ".join(
            get_sentiment_style(lbl)["display"] for lbl in bundle["supported_labels"]
        )
        confidence_text = (
            "Supported (`predict_proba`)"
            if bundle["supports_confidence"]
            else "Not exposed by pipeline"
        )
        input_mode_text = (
            "Optional Title + Review Text"
            if input_cfg == "title_and_review"
            else "Review Text"
        )

        st.table(
            {
                "Model": metadata.get("model_name", type(bundle["pipeline"]).__name__),
                "Version": str(metadata.get("model_version", "N/A")),
                "Input Format": input_mode_text,
                "Classes": labels_display,
                "Probabilities": confidence_text,
                "Session Scored": str(len(st.session_state.get("analysis_history", []))),
            },
            border="horizontal",
        )

        test_metrics = metadata.get("test_evaluation_metrics")
        if isinstance(test_metrics, dict) and test_metrics:
            eval_exp = st.expander(
                "Evaluation Metrics",
                icon=":material/assessment:",
                on_change="rerun",
            )
            if eval_exp.open:
                with eval_exp:
                    test_n = metadata.get("test_samples")
                    if test_n is not None:
                        st.caption(f"Evaluated on {int(test_n):,} held-out test reviews.")
                    metric_rows: dict[str, str] = {}
                    for key, label in (
                        ("accuracy", "Accuracy"),
                        ("macro_f1", "Macro F1"),
                        ("weighted_f1", "Weighted F1"),
                    ):
                        if key in test_metrics:
                            metric_rows[label] = f"{float(test_metrics[key]):.1%}"
                    if metric_rows:
                        st.table(metric_rows, border="horizontal")

        st.caption(
            "Predictions come directly from the loaded `sentiment_pipeline.joblib` artifact."
        )


def render_intro_section(bundle: dict[str, Any]) -> None:
    """Render Section A: Home / Introduction and user guide."""
    st.title(":material/analytics: PRODUCT SENTIMENT ANALYSIS")
    st.markdown(
        "**Understand customer opinions. Discover product sentiment. Make better decisions.**"
    )

    with st.container(border=True):
        st.markdown(
            "Product Sentiment Analysis uses Natural Language Processing and a trained "
            "machine learning classifier to evaluate customer product reviews and identify "
            "whether the underlying opinion is "
            + ", ".join(
                f"**{get_sentiment_style(lbl)['display']}**"
                for lbl in bundle["supported_labels"]
            )
            + "."
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(":material/edit_note: **1. Enter or upload reviews**")
            st.caption(
                "Test an individual review (with an optional title) or upload a CSV batch for bulk scoring."
            )
        with col2:
            st.markdown(":material/psychology: **2. Inspect model output**")
            st.caption(
                "View the predicted class, probabilities, margin, and the exact TF-IDF terms driving it."
            )
        with col3:
            st.markdown(":material/dashboard: **3. Explore the dashboard**")
            st.caption(
                "Track sentiment trends, frequent-term word clouds, and model performance diagnostics."
            )


def render_probability_chart(probabilities: dict[str, float]) -> None:
    """Render a themed horizontal Altair bar chart of class probabilities."""
    rows = []
    for raw_label, prob in probabilities.items():
        style = get_sentiment_style(raw_label)
        rows.append(
            {
                "Sentiment": style["display"],
                "Probability": float(prob),
                "Percentage": f"{float(prob):.1%}",
                "Color": style["hex"],
            }
        )
    prob_df = pd.DataFrame(rows).sort_values("Probability", ascending=False)
    is_dark = getattr(st.context.theme, "type", "light") == "dark"
    label_text_color = "#E2E8F0" if is_dark else "#1E293B"

    bars = (
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusEnd=5, height=24)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1.18]),
                axis=alt.Axis(
                    format="%",
                    title="Probability",
                    values=[0.0, 0.25, 0.5, 0.75, 1.0],
                ),
            ),
            y=alt.Y("Sentiment:N", sort="-x", title=None),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Sentiment:N", title="Class"),
                alt.Tooltip("Probability:Q", title="Probability", format=".2%"),
            ],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, fontWeight="bold").encode(
        text="Percentage:N",
        color=alt.value(label_text_color),
    )
    chart = (bars + labels).properties(height=max(110, 42 * len(prob_df)))
    chart_kwargs: dict[str, Any] = {}
    if _supports_param(st.altair_chart, "alt"):
        chart_kwargs["alt"] = (
            "Horizontal bar chart of predicted probabilities across sentiment classes"
        )
    st.altair_chart(chart, **chart_kwargs)


def run_single_prediction(bundle: dict[str, Any]) -> None:
    """Validate single-review input, score via predict.py, and log to session history."""
    predict_mod = _require_predict()
    raw_review = st.session_state.get("single_review", "")
    raw_title = st.session_state.get("single_title", "")

    st.session_state["single_validation_error"] = None
    st.session_state["single_prediction_error"] = None

    try:
        cleaned_review = predict_mod.validate_review_text(raw_review)
    except ValueError:
        st.session_state["single_result"] = None
        st.session_state["single_validation_error"] = (
            "Please enter a product review before clicking Analyze Sentiment."
        )
        return

    use_title = bundle["input_configuration"] == "title_and_review"
    cleaned_title = predict_mod.normalize_text(raw_title) if use_title else ""
    title_arg = cleaned_title if cleaned_title else None
    prepared_input = (
        predict_mod.prepare_input_text(cleaned_review, title_arg) if use_title else cleaned_review
    )

    try:
        with st.spinner("Analyzing product review sentiment..."):
            if bundle["supports_confidence"]:
                output = predict_mod.predict_sentiment_with_confidence(
                    cleaned_review,
                    title=title_arg,
                    model_path=PIPELINE_PATH,
                )
                sentiment = str(output["sentiment"]).strip().lower()
                confidence = float(output["confidence"])
                probabilities = {
                    str(k).strip().lower(): float(v)
                    for k, v in output["probabilities"].items()
                }
            else:
                sentiment = str(
                    predict_mod.predict_sentiment(
                        cleaned_review,
                        title=title_arg,
                        model_path=PIPELINE_PATH,
                    )
                ).strip().lower()
                confidence = None
                probabilities = None

            explanation = explain_prediction(bundle["pipeline"], prepared_input, sentiment)
    except Exception as exc:
        st.session_state["single_result"] = None
        st.session_state["single_prediction_error"] = (
            f"An error occurred while generating the prediction: {exc}"
        )
        return

    margin: float | None = None
    runner_up: str | None = None
    if probabilities and len(probabilities) >= 2:
        sorted_probs = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        runner_up = sorted_probs[1][0]
        margin = float(sorted_probs[0][1]) - float(sorted_probs[1][1])

    result_payload = {
        "sentiment": sentiment,
        "confidence": confidence,
        "margin": margin,
        "runner_up": runner_up,
        "probabilities": probabilities,
        "submitted_title": title_arg,
        "submitted_review": cleaned_review,
        "prepared_input": prepared_input,
        "explanation": explanation,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    st.session_state["single_result"] = result_payload

    history = list(st.session_state.get("analysis_history", []))
    history.append(
        {
            "Review #": len(history) + 1,
            "Time": result_payload["timestamp"],
            "Title": title_arg or "",
            "Review Text": cleaned_review,
            "Sentiment": sentiment,
            "Confidence (%)": round(confidence * 100.0, 1) if confidence is not None else None,
            "Matched Terms": explanation.get("matched_terms", 0),
        }
    )
    st.session_state["analysis_history"] = history


def render_single_result_card(bundle: dict[str, Any], result: dict[str, Any]) -> None:
    """Render the enhanced prediction output card with confidence and token drivers."""
    sentiment_key = result["sentiment"]
    style = get_sentiment_style(sentiment_key)
    color_token = style["badge_color"]

    with st.container(border=True):
        st.badge(style["display"], icon=style["icon"], color=color_token)
        st.markdown(f"### :{color_token}[Predicted Sentiment: **{style['display']}**]")
        st.caption(style["description"])

    confidence = result.get("confidence")
    probabilities = result.get("probabilities")
    margin = result.get("margin")
    runner_up = result.get("runner_up")
    explanation = result.get("explanation", {})
    matched_terms = int(explanation.get("matched_terms", 0))

    if confidence is not None:
        if margin is not None and runner_up is not None:
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric(
                "Predicted Class",
                style["display"],
                border=True,
                height="stretch",
            )
            m_col2.metric(
                "Confidence",
                f"{confidence:.1%}",
                border=True,
                height="stretch",
            )
            m_col3.metric(
                f"Lead vs {get_sentiment_style(runner_up)['display']}",
                f"+{margin:.1%}",
                border=True,
                height="stretch",
            )
        else:
            m_col1, m_col2 = st.columns(2)
            m_col1.metric(
                "Predicted Class",
                style["display"],
                border=True,
                height="stretch",
            )
            m_col2.metric(
                "Confidence",
                f"{confidence:.1%}",
                border=True,
                height="stretch",
            )
    else:
        st.metric("Predicted Class", style["display"], border=True)

    advisory_reasons: list[str] = []
    if confidence is not None and confidence < 0.55:
        advisory_reasons.append(f"moderate/low probability ({confidence:.1%})")
    if margin is not None and margin < 0.15 and runner_up is not None:
        advisory_reasons.append(
            f"close margin (+{margin:.1%} over {get_sentiment_style(runner_up)['display']})"
        )
    if explanation.get("supported") and matched_terms < 3:
        advisory_reasons.append(
            f"only {matched_terms} recognized vocabulary n-gram(s)"
        )

    if advisory_reasons:
        st.warning(
            f"This prediction has {', '.join(advisory_reasons)}. The pre-trained TF-IDF model was "
            "trained on Women's Clothing reviews with `class_weight='balanced'`, so very short, "
            "mixed-contrast, or out-of-domain phrases can score close to Neutral or Negative.",
            title="Borderline / low-confidence signal",
            icon=":material/info:",
        )

    if probabilities:
        with st.container(border=True):
            st.markdown("**Class Probability Breakdown**")
            for raw_label, prob in sorted(
                probabilities.items(), key=lambda item: item[1], reverse=True
            ):
                cls_style = get_sentiment_style(raw_label)
                clamped = min(max(float(prob), 0.0), 1.0)
                st.progress(clamped, text=f"{cls_style['display']}: **{clamped:.1%}**")

            render_probability_chart(probabilities)
            cal_note = bundle["metadata"].get("probability_calibration_note")
            if cal_note:
                st.caption(cal_note)

    drivers = explanation.get("drivers") or []
    if explanation.get("supported") and drivers:
        with st.container(border=True):
            st.markdown("**Key Terms Driving This Prediction**")
            st.caption(
                f"Matched **{matched_terms}** trained vocabulary n-gram(s). "
                f"Positive weights push toward **{style['display']}**; negative weights push away."
            )
            driver_df = pd.DataFrame(
                [
                    {
                        "Term / N-gram": d["term"],
                        "Direction": (
                            f"Supports {style['display']}"
                            if d["contribution"] >= 0
                            else f"Opposes {style['display']}"
                        ),
                        "Impact": round(float(d["contribution"]), 3),
                    }
                    for d in drivers
                ]
            )
            st.table(driver_df.set_index("Term / N-gram"), border="horizontal")

    with st.container(border=True):
        st.markdown("**Submitted Review Details**")
        if result.get("submitted_title"):
            st.caption("Title")
            st.text(result["submitted_title"])
        st.caption("Review")
        st.text(result["submitted_review"])
        submitted_text = result["submitted_review"]
        st.caption(
            f"{len(submitted_text):,} characters · {len(submitted_text.split()):,} words"
        )
        if result.get("prepared_input") and result["prepared_input"] != submitted_text:
            prep_exp = st.expander("Normalized Model Input", on_change="rerun")
            if prep_exp.open:
                with prep_exp:
                    st.caption("Combined string passed into the TF-IDF pipeline:")
                    st.text(result["prepared_input"])


def render_single_review_tab(bundle: dict[str, Any]) -> None:
    """Render Sections B & C: Single Review Sentiment Analysis and Prediction Result."""
    input_col, result_col = st.columns([1.05, 1.05], gap="large")

    with input_col:
        with st.container(border=True):
            st.subheader(":material/rate_review: Single Review Sentiment Analysis")
            st.caption(
                "Enter customer feedback below to classify sentiment using the trained model."
            )

            st.caption("Quick-fill a sample review (runs real model on click):")
            with st.container(horizontal=True):
                for example_label in EXAMPLE_REVIEWS:
                    st.button(
                        example_label,
                        key=f"example_{example_label.lower().replace(' ', '_')}",
                        on_click=load_example_into_inputs,
                        args=(example_label,),
                    )

            if bundle["input_configuration"] == "title_and_review":
                st.text_input(
                    "Review Title (Optional)",
                    key="single_title",
                    max_chars=200,
                    placeholder="e.g., Soft fabric and great everyday fit",
                    help=(
                        "Optional headline. The trained pipeline combines Title and Review Text "
                        "when a title is provided."
                    ),
                )

            review_value = st.text_area(
                "Product Review",
                key="single_review",
                height=210,
                max_chars=5000,
                placeholder="Write or paste a customer product review here...",
                help="Required. Empty or whitespace-only reviews are rejected before prediction.",
            )

            normalized_preview = _require_predict().normalize_text(review_value or "")
            word_count = len(normalized_preview.split()) if normalized_preview else 0
            st.caption(f"{len(normalized_preview):,} characters · {word_count:,} words")

            with st.container(horizontal=True):
                analyze_clicked = st.button(
                    "Analyze Sentiment",
                    key="analyze_single_btn",
                    type="primary",
                    icon=":material/analytics:",
                )
                st.button(
                    "Clear",
                    key="clear_single_btn",
                    icon=":material/refresh:",
                    on_click=clear_single_analysis,
                )

    if analyze_clicked:
        run_single_prediction(bundle)

    with result_col:
        with st.container(border=True):
            st.subheader(":material/fact_check: Prediction Result")

            validation_error = st.session_state.get("single_validation_error")
            prediction_error = st.session_state.get("single_prediction_error")
            result = st.session_state.get("single_result")

            if validation_error:
                st.warning(
                    validation_error,
                    title="Review text required",
                    icon=":material/warning:",
                )
            elif prediction_error:
                st.error(
                    prediction_error,
                    title="Prediction failed",
                    icon=":material/error:",
                )
            elif result is None:
                st.info(
                    "Enter a product review and click **Analyze Sentiment** to display the "
                    "trained model's prediction.",
                    title="Awaiting review",
                    icon=":material/hourglass_empty:",
                )
            else:
                render_single_result_card(bundle, result)


def render_batch_analysis_tab(bundle: dict[str, Any]) -> None:
    """Render Section E: Batch CSV Upload Sentiment Analysis reusing predict.py."""
    with st.container(border=True):
        st.subheader(":material/upload_file: Batch Review Analysis (CSV)")
        st.caption(
            "Upload a CSV file containing customer reviews to score rows in bulk using the "
            "existing `predict_batch` inference pipeline."
        )

        uploaded_file = st.file_uploader(
            "Upload product reviews CSV",
            type=["csv"],
            key="batch_csv_uploader",
            help="Select a CSV file with a review text column and an optional title column.",
        )

        if uploaded_file is None:
            clear_batch_analysis()
            st.session_state["batch_file_signature"] = None
            st.info(
                "Choose a `.csv` file above to map columns and run batch sentiment predictions.",
                title="No CSV uploaded",
                icon=":material/table_view:",
            )
            return

        file_sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("batch_file_signature") != file_sig:
            clear_batch_analysis()
            st.session_state["batch_file_signature"] = file_sig

        try:
            df = read_csv_safely(uploaded_file)
        except Exception as exc:
            st.error(
                f"Could not read '{uploaded_file.name}': {exc}",
                title="Invalid CSV file",
                icon=":material/error:",
            )
            return

        if df.empty or len(df.columns) == 0:
            st.warning(
                "The uploaded CSV contains no rows or columns to analyze.",
                title="Empty dataset",
                icon=":material/warning:",
            )
            return

        columns = [str(c) for c in df.columns]
        review_default_idx = detect_preferred_column(
            columns,
            ("Review Text", "review_text", "review", "text", "comment", "feedback"),
        )

        col_map1, col_map2 = st.columns(2)
        with col_map1:
            review_col = st.selectbox(
                "Review Text Column",
                options=columns,
                index=review_default_idx,
                key="batch_review_col",
            )

        title_col: str | None = None
        if bundle["input_configuration"] == "title_and_review":
            title_options = ["(None)", *columns]
            matched_title_idx = 0
            for idx, col in enumerate(columns, start=1):
                if col.strip().lower() in {"title", "review title", "headline", "summary"}:
                    matched_title_idx = idx
                    break
            with col_map2:
                selected_title = st.selectbox(
                    "Title Column (Optional)",
                    options=title_options,
                    index=matched_title_idx,
                    key="batch_title_col",
                )
                if selected_title != "(None)" and selected_title != review_col:
                    title_col = selected_title
                elif selected_title == review_col:
                    st.caption("Title column matches review column; ignoring duplicate title.")

        st.caption(
            f"Loaded **{len(df):,}** rows and **{len(columns)}** columns from `{uploaded_file.name}`."
        )

        with st.container(horizontal=True):
            run_batch = st.button(
                "Analyze CSV Reviews",
                key="run_batch_btn",
                type="primary",
                icon=":material/play_arrow:",
            )
            st.button(
                "Clear Results",
                key="clear_batch_btn",
                icon=":material/refresh:",
                on_click=clear_batch_analysis,
            )

    if run_batch:
        predict_mod = _require_predict()
        st.session_state["batch_error"] = None
        valid_positions: list[int] = []
        valid_reviews: list[str] = []
        valid_titles: list[str | None] = []
        skipped_count = 0

        raw_reviews = df[review_col].tolist()
        raw_titles = df[title_col].tolist() if title_col is not None else [None] * len(df)

        for pos_idx, (raw_rev, raw_ttl) in enumerate(zip(raw_reviews, raw_titles)):
            try:
                cleaned_rev = predict_mod.validate_review_text(raw_rev)
            except ValueError:
                skipped_count += 1
                continue

            if title_col is not None and not predict_mod._is_missing_value(raw_ttl):
                norm_title = predict_mod.normalize_text(raw_ttl)
                title_val: str | None = norm_title if norm_title else None
            else:
                title_val = None

            valid_positions.append(pos_idx)
            valid_reviews.append(cleaned_rev)
            valid_titles.append(title_val)

        if not valid_reviews:
            st.session_state["batch_result_df"] = None
            st.session_state["batch_meta"] = {}
            st.session_state["batch_error"] = (
                f"No valid non-empty review strings were found in column '{review_col}'."
            )
        else:
            try:
                with st.spinner(f"Scoring {len(valid_reviews):,} reviews with trained model..."):
                    titles_arg = valid_titles if title_col is not None else None
                    result_df = df.iloc[valid_positions].copy()

                    if bundle["supports_confidence"]:
                        outputs = predict_mod.predict_batch_with_confidence(
                            valid_reviews,
                            titles=titles_arg,
                            model_path=PIPELINE_PATH,
                        )
                        result_df["predicted_sentiment"] = [
                            str(item["sentiment"]).strip().lower() for item in outputs
                        ]
                        result_df["confidence_pct"] = [
                            round(float(item["confidence"]) * 100.0, 1) for item in outputs
                        ]
                        for lbl in bundle["supported_labels"]:
                            result_df[f"prob_{lbl}"] = [
                                round(float(item["probabilities"].get(lbl, 0.0)) * 100.0, 1)
                                for item in outputs
                            ]
                    else:
                        labels_out = predict_mod.predict_batch(
                            valid_reviews,
                            titles=titles_arg,
                            model_path=PIPELINE_PATH,
                        )
                        result_df["predicted_sentiment"] = [
                            str(lbl).strip().lower() for lbl in labels_out
                        ]

                    st.session_state["batch_result_df"] = result_df
                    st.session_state["batch_meta"] = {
                        "review_col": review_col,
                        "title_col": title_col,
                        "skipped_count": skipped_count,
                        "filename": uploaded_file.name,
                    }
            except Exception as exc:
                st.session_state["batch_result_df"] = None
                st.session_state["batch_meta"] = {}
                st.session_state["batch_error"] = f"Batch prediction failed: {exc}"

    batch_error = st.session_state.get("batch_error")
    if batch_error:
        st.error(batch_error, title="Batch analysis error", icon=":material/error:")
        return

    result_df = st.session_state.get("batch_result_df")
    if result_df is None:
        return

    batch_meta = st.session_state.get("batch_meta", {})
    skipped_count = int(batch_meta.get("skipped_count", 0))
    analyzed_review_col = batch_meta.get("review_col", review_col)
    if skipped_count > 0:
        st.warning(
            f"Skipped {skipped_count:,} row(s) with empty, missing, or non-text review values in '{analyzed_review_col}'.",
            title="Some rows skipped",
            icon=":material/warning:",
        )

    total_scored = len(result_df)
    counts = result_df["predicted_sentiment"].value_counts()

    extra_cols = 2 if bundle["supports_confidence"] else 1
    metric_cols = st.columns(len(bundle["supported_labels"]) + extra_cols)
    metric_cols[0].metric(
        "Reviews Analyzed",
        f"{total_scored:,}",
        border=True,
        height="stretch",
    )
    offset = 1
    if bundle["supports_confidence"]:
        avg_conf = float(result_df["confidence_pct"].mean())
        metric_cols[1].metric(
            "Avg Confidence",
            f"{avg_conf:.1f}%",
            border=True,
            height="stretch",
        )
        offset = 2

    for col_idx, lbl in enumerate(bundle["supported_labels"], start=offset):
        style = get_sentiment_style(lbl)
        count_val = int(counts.get(lbl, 0))
        pct_val = (count_val / total_scored * 100.0) if total_scored else 0.0
        metric_cols[col_idx].metric(
            style["display"],
            f"{count_val:,} ({pct_val:.1f}%)",
            border=True,
            height="stretch",
        )

    with st.container(border=True):
        st.markdown("**Predicted Sentiment Distribution**")
        dist_rows = []
        for lbl in bundle["supported_labels"]:
            style = get_sentiment_style(lbl)
            cnt = int(counts.get(lbl, 0))
            dist_rows.append(
                {
                    "Sentiment": style["display"],
                    "Reviews": cnt,
                    "Color": style["hex"],
                }
            )
        dist_df = pd.DataFrame(dist_rows)
        dist_chart = (
            alt.Chart(dist_df)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Sentiment:N", sort=None, title="Predicted Sentiment"),
                y=alt.Y("Reviews:Q", title="Review Count"),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=[
                    alt.Tooltip("Sentiment:N"),
                    alt.Tooltip("Reviews:Q", format=","),
                ],
            )
            .properties(height=240)
        )
        dist_kwargs: dict[str, Any] = {}
        if _supports_param(st.altair_chart, "alt"):
            dist_kwargs["alt"] = (
                "Bar chart of predicted sentiment counts from the uploaded CSV batch"
            )
        st.altair_chart(dist_chart, **dist_kwargs)

    with st.container(border=True):
        st.markdown("**Prediction Results Table**")
        display_labels = [get_sentiment_style(lbl)["display"] for lbl in bundle["supported_labels"]]
        selected_display = st.pills(
            "Filter by sentiment",
            options=display_labels,
            default=display_labels,
            selection_mode="multi",
            key="batch_sentiment_filter",
        )
        display_to_raw = {
            get_sentiment_style(lbl)["display"]: lbl for lbl in bundle["supported_labels"]
        }
        active_raw_labels = [
            display_to_raw[d] for d in (selected_display or []) if d in display_to_raw
        ]
        filtered_df = (
            result_df[result_df["predicted_sentiment"].isin(active_raw_labels)]
            if active_raw_labels
            else result_df.iloc[0:0]
        )

        col_cfg: dict[str, Any] = {
            "predicted_sentiment": st.column_config.TextColumn("Predicted Sentiment"),
        }
        if bundle["supports_confidence"]:
            col_cfg["confidence_pct"] = st.column_config.ProgressColumn(
                "Confidence",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            )
            for lbl in bundle["supported_labels"]:
                col_cfg[f"prob_{lbl}"] = st.column_config.NumberColumn(
                    f"{get_sentiment_style(lbl)['display']} (%)",
                    format="%.1f%%",
                )

        df_kwargs: dict[str, Any] = {
            "hide_index": True,
            "column_config": col_cfg,
        }
        if _supports_param(st.dataframe, "alt"):
            df_kwargs["alt"] = "Batch sentiment analysis results table"
        st.dataframe(filtered_df, **df_kwargs)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions CSV",
            data=csv_bytes,
            file_name="sentiment_predictions.csv",
            mime="text/csv",
            icon=":material/download:",
            key="download_batch_csv_btn",
        )


def render_wordcloud_and_keywords(
    texts: list[str],
    selected_labels: list[str],
    supported_labels: list[str],
) -> None:
    """Render Word Cloud image (with pure-Python fallback) and Top 15 Keywords chart."""
    freq_map = compute_word_frequencies(tuple(texts), max_words=100)
    if not freq_map:
        st.info(
            "No non-stopword review terms are available for the current filter selection.",
            title="No text available",
            icon=":material/text_fields:",
        )
        return

    colormap = (
        get_sentiment_style(selected_labels[0])["colormap"]
        if len(selected_labels) == 1
        else "viridis"
    )
    is_dark = getattr(st.context.theme, "type", "light") == "dark"
    wc_array = build_wordcloud_image(
        tuple(freq_map.items()),
        colormap=colormap,
        is_dark=is_dark,
    )

    wc_col, kw_col = st.columns([1.2, 1.0], gap="medium")

    with wc_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Review Word Cloud**")
            scope_text = (
                get_sentiment_style(selected_labels[0])["display"]
                if len(selected_labels) == 1
                else "Selected Sentiments"
            )
            st.caption(f"Most frequent meaningful words in **{scope_text}** reviews.")
            if wc_array is not None:
                img_kwargs: dict[str, Any] = {"width": "stretch"}
                if _supports_param(st.image, "alt"):
                    img_kwargs["alt"] = f"Word cloud of frequent terms in {scope_text} reviews"
                st.image(wc_array, **img_kwargs)
            else:
                st.info(
                    "Install `wordcloud>=1.9.0` (listed in `requirements.txt`) to display the "
                    "graphic word cloud image; showing exact keyword frequencies on the right.",
                    title="Optional package missing",
                    icon=":material/info:",
                )

    with kw_col:
        with st.container(border=True, height="stretch"):
            st.markdown("**Top 15 Keywords**")
            st.caption("Exact frequency counts matching the Word Cloud.")
            top_items = list(freq_map.items())[:15]
            kw_df = pd.DataFrame(top_items, columns=["Keyword", "Frequency"])
            accent_hex = (
                get_sentiment_style(selected_labels[0])["hex"]
                if len(selected_labels) == 1
                else "#1D4ED8"
            )
            kw_chart = (
                alt.Chart(kw_df)
                .mark_bar(cornerRadiusEnd=4, color=accent_hex)
                .encode(
                    x=alt.X("Frequency:Q", title="Occurrences"),
                    y=alt.Y("Keyword:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Keyword:N"),
                        alt.Tooltip("Frequency:Q", format=","),
                    ],
                )
                .properties(height=310)
            )
            kw_kwargs: dict[str, Any] = {}
            if _supports_param(st.altair_chart, "alt"):
                kw_kwargs["alt"] = "Horizontal bar chart of top 15 review keywords by frequency"
            st.altair_chart(kw_chart, **kw_kwargs)


def render_model_diagnostics_section(bundle: dict[str, Any]) -> None:
    """Render verified evaluation metrics and confusion matrix from model_metadata.json."""
    metadata = bundle["metadata"]
    test_metrics = metadata.get("test_evaluation_metrics")
    cm = metadata.get("confusion_matrix")
    cm_labels = metadata.get("confusion_matrix_labels", bundle["supported_labels"])

    if not test_metrics and not cm:
        return

    with st.container(border=True):
        st.markdown("**Model Evaluation & Misclassification Diagnostics**")
        st.caption(
            "Real evaluation scores from `model_metadata.json` on the untouched 20% test split "
            f"({int(metadata.get('test_samples', 0)):,} reviews)."
        )

        diag_cols = st.columns([1.0, 1.15], gap="medium")
        with diag_cols[0]:
            if isinstance(test_metrics, dict):
                metrics_table = {
                    "Overall Accuracy": f"{float(test_metrics.get('accuracy', 0.0)):.2%}",
                    "Macro F1-Score": f"{float(test_metrics.get('macro_f1', 0.0)):.2%}",
                    "Weighted F1-Score": f"{float(test_metrics.get('weighted_f1', 0.0)):.2%}",
                    "Positive F1-Score": f"{float(test_metrics.get('positive_f1', 0.0)):.2%}",
                    "Negative F1-Score": f"{float(test_metrics.get('negative_f1', 0.0)):.2%}",
                    "Neutral F1-Score": f"{float(test_metrics.get('neutral_f1', 0.0)):.2%}",
                }
                st.table(metrics_table, border="horizontal")
            neutral_f1 = test_metrics.get("neutral_f1")
            positive_f1 = test_metrics.get("positive_f1")

            if neutral_f1 is not None and positive_f1 is not None:
                st.info(
                f"Neutral F1-Score: {neutral_f1:.1%} | "
                f"Positive F1-Score: {positive_f1:.1%}. "
                "The difference indicates that the model performs "
                "differently across sentiment classes."
                )

        with diag_cols[1]:
            if isinstance(cm, list) and cm_labels:
                heat_rows = []
                for i, true_lbl in enumerate(cm_labels):
                    row_vals = cm[i]
                    row_total = sum(row_vals) or 1
                    for j, pred_lbl in enumerate(cm_labels):
                        cnt = int(row_vals[j])
                        heat_rows.append(
                            {
                                "True": get_sentiment_style(true_lbl)["display"],
                                "Predicted": get_sentiment_style(pred_lbl)["display"],
                                "Count": cnt,
                                "Rate": cnt / row_total,
                            }
                        )
                cm_df = pd.DataFrame(heat_rows)
                base = alt.Chart(cm_df).encode(
                    x=alt.X("Predicted:N", sort=None, title="Predicted Class"),
                    y=alt.Y("True:N", sort=None, title="Actual Class"),
                )
                heatmap = base.mark_rect(cornerRadius=4).encode(
                    color=alt.Color("Rate:Q", scale=alt.Scale(scheme="blues"), title="Recall"),
                    tooltip=[
                        alt.Tooltip("True:N"),
                        alt.Tooltip("Predicted:N"),
                        alt.Tooltip("Count:Q", format=","),
                        alt.Tooltip("Rate:Q", format=".1%"),
                    ],
                )
                text_layer = base.mark_text(fontWeight="bold").encode(
                    text=alt.Text("Count:Q", format=","),
                    color=alt.condition(
                        alt.datum.Rate > 0.5,
                        alt.value("#FFFFFF"),
                        alt.value("#0F172A"),
                    ),
                )
                cm_chart = (heatmap + text_layer).properties(height=250)
                cm_kwargs: dict[str, Any] = {}
                if _supports_param(st.altair_chart, "alt"):
                    cm_kwargs["alt"] = "Test-set confusion matrix across Negative, Neutral, and Positive classes"
                st.altair_chart(cm_chart, **cm_kwargs)


def render_dashboard_tab(bundle: dict[str, Any]) -> None:
    """Render the Clear Dashboard with KPIs, Trend Charts, Word Cloud, and Reset controls."""
    if st.session_state.pop("dashboard_cleared_notice", False):
        st.toast("Dashboard cleared.", icon=":material/check_circle:")

    supported_labels = bundle["supported_labels"]
    display_labels = [get_sentiment_style(lbl)["display"] for lbl in supported_labels]
    display_to_raw = {get_sentiment_style(lbl)["display"]: lbl for lbl in supported_labels}

    history = st.session_state.get("analysis_history", [])
    batch_df = st.session_state.get("batch_result_df")
    has_dataset = DATASET_PATH.exists()

    source_options: list[str] = []
    if has_dataset:
        source_options.append("Dataset Overview")
    source_options.append("Live Session History")
    if batch_df is not None:
        source_options.append("Batch CSV Results")

    default_source = source_options[0]
    if batch_df is not None and not has_dataset:
        default_source = "Batch CSV Results"
    elif history and not has_dataset:
        default_source = "Live Session History"

    with st.container(border=True):
        header_cols = st.columns([3, 1], vertical_alignment="center")
        with header_cols[0]:
            st.subheader(":material/dashboard: Sentiment Analytics Dashboard")
            st.caption(
                "Explore sentiment trends, word clouds, and model performance diagnostics."
            )
        with header_cols[1]:
            with st.container(horizontal_alignment="right"):
                st.button(
                    "Clear Dashboard",
                    key="clear_dashboard_btn",
                    icon=":material/delete_sweep:",
                    on_click=clear_dashboard_state,
                    args=(
                        display_labels,
                        "Dataset Overview" if has_dataset else "Live Session History",
                    ),
                )

        if st.session_state.get("dashboard_source") not in source_options:
            st.session_state["dashboard_source"] = default_source

        ctrl_col1, ctrl_col2 = st.columns([1.1, 1.0])
        with ctrl_col1:
            selected_source = st.segmented_control(
                "Data Source",
                options=source_options,
                required=True,
                key="dashboard_source",
            )
        with ctrl_col2:
            if st.session_state.get("dashboard_sentiment_filter") is None:
                st.session_state["dashboard_sentiment_filter"] = list(display_labels)
            selected_display = st.pills(
                "Filter Sentiments",
                options=display_labels,
                selection_mode="multi",
                key="dashboard_sentiment_filter",
            )

    active_raw_labels = [
        display_to_raw[d] for d in (selected_display or []) if d in display_to_raw
    ]
    if not active_raw_labels:
        st.warning(
            "Select at least one sentiment class above to display dashboard charts and word cloud.",
            title="No sentiment selected",
            icon=":material/filter_list:",
        )
        return

    color_domain = [get_sentiment_style(lbl)["display"] for lbl in supported_labels]
    color_range = [get_sentiment_style(lbl)["hex"] for lbl in supported_labels]

    if selected_source == "Dataset Overview" and has_dataset:
        raw_df = load_reference_dataset(str(DATASET_PATH))
        depts = sorted(str(d) for d in raw_df["Department Name"].dropna().unique())
        if st.session_state.get("dashboard_dept_filter") is None:
            st.session_state["dashboard_dept_filter"] = depts
        selected_depts = st.multiselect(
            "Filter by Product Department",
            options=depts,
            key="dashboard_dept_filter",
        )
        filtered = raw_df[
            raw_df["Sentiment"].isin(active_raw_labels)
            & raw_df["Department Name"].isin(selected_depts or [])
        ].copy()

        if filtered.empty:
            st.info(
                "No dataset reviews match the current department and sentiment filters.",
                title="No matching rows",
                icon=":material/filter_alt_off:",
            )
            return

        total_n = len(filtered)
        counts = filtered["Sentiment"].value_counts()
        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Dataset Reviews", f"{total_n:,}", border=True, height="stretch")
        for idx, lbl in enumerate(supported_labels[:3], start=1):
            st_style = get_sentiment_style(lbl)
            cnt = int(counts.get(lbl, 0))
            pct = cnt / total_n * 100.0
            kpi_cols[idx].metric(
                st_style["display"],
                f"{cnt:,} ({pct:.1f}%)",
                border=True,
                height="stretch",
            )

        trend_col1, trend_col2 = st.columns(2, gap="medium")
        with trend_col1:
            with st.container(border=True, height="stretch"):
                st.markdown("**Sentiment Trend by Customer Age Group**")
                st.caption("Percentage mix of sentiment classes across customer age bands.")
                age_grouped = (
                    filtered.dropna(subset=["Age Group"])
                    .groupby(["Age Group", "Sentiment"], observed=False)
                    .size()
                    .reset_index(name="Count")
                )
                age_totals = age_grouped.groupby("Age Group", observed=False)["Count"].transform("sum")
                age_grouped["Share"] = age_grouped["Count"] / age_totals.replace(0, 1)
                age_grouped["Sentiment Label"] = age_grouped["Sentiment"].map(
                    lambda s: get_sentiment_style(s)["display"]
                )
                age_grouped["Age Group"] = age_grouped["Age Group"].astype(str)

                age_chart = (
                    alt.Chart(age_grouped)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X(
                            "Age Group:N",
                            sort=["18–24", "25–34", "35–44", "45–54", "55–64", "65+"],
                            title="Customer Age Group",
                        ),
                        y=alt.Y("Share:Q", axis=alt.Axis(format="%"), title="Share of Reviews"),
                        color=alt.Color(
                            "Sentiment Label:N",
                            scale=alt.Scale(domain=color_domain, range=color_range),
                            title="Sentiment",
                        ),
                        tooltip=[
                            alt.Tooltip("Age Group:N"),
                            alt.Tooltip("Sentiment Label:N", title="Sentiment"),
                            alt.Tooltip("Count:Q", format=","),
                            alt.Tooltip("Share:Q", format=".1%"),
                        ],
                    )
                    .properties(height=270)
                )
                t1_kwargs: dict[str, Any] = {}
                if _supports_param(st.altair_chart, "alt"):
                    t1_kwargs["alt"] = "Line chart showing sentiment share trends across customer age groups"
                st.altair_chart(age_chart, **t1_kwargs)

        with trend_col2:
            with st.container(border=True, height="stretch"):
                st.markdown("**Sentiment Trend Across Departments**")
                st.caption("Normalized sentiment breakdown by product department.")
                dept_grouped = (
                    filtered.groupby(["Department Name", "Sentiment"])
                    .size()
                    .reset_index(name="Count")
                )
                dept_totals = dept_grouped.groupby("Department Name")["Count"].transform("sum")
                dept_grouped["Share"] = dept_grouped["Count"] / dept_totals.replace(0, 1)
                dept_grouped["Sentiment Label"] = dept_grouped["Sentiment"].map(
                    lambda s: get_sentiment_style(s)["display"]
                )

                dept_chart = (
                    alt.Chart(dept_grouped)
                    .mark_bar(cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("Department Name:N", title="Department"),
                        y=alt.Y("Share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share"),
                        color=alt.Color(
                            "Sentiment Label:N",
                            scale=alt.Scale(domain=color_domain, range=color_range),
                            title="Sentiment",
                        ),
                        tooltip=[
                            alt.Tooltip("Department Name:N"),
                            alt.Tooltip("Sentiment Label:N", title="Sentiment"),
                            alt.Tooltip("Count:Q", format=","),
                            alt.Tooltip("Share:Q", format=".1%"),
                        ],
                    )
                    .properties(height=270)
                )
                t2_kwargs: dict[str, Any] = {}
                if _supports_param(st.altair_chart, "alt"):
                    t2_kwargs["alt"] = "Stacked bar chart comparing sentiment proportions across product departments"
                st.altair_chart(dept_chart, **t2_kwargs)

        review_texts = filtered["Review Text"].dropna().astype(str).tolist()
        render_wordcloud_and_keywords(review_texts, active_raw_labels, supported_labels)
        render_model_diagnostics_section(bundle)
        return

    # Live Session History or Batch CSV Results
    if selected_source == "Batch CSV Results" and batch_df is not None:
        batch_meta = st.session_state.get("batch_meta", {})
        rev_col = batch_meta.get("review_col", "Review Text")
        live_df = pd.DataFrame(
            {
                "Sequence": range(1, len(batch_df) + 1),
                "Review Text": batch_df[rev_col].astype(str).tolist(),
                "Sentiment": batch_df["predicted_sentiment"].astype(str).tolist(),
                "Confidence (%)": (
                    batch_df["confidence_pct"].astype(float).tolist()
                    if "confidence_pct" in batch_df.columns
                    else [None] * len(batch_df)
                ),
            }
        )
    else:
        if not history:
            st.info(
                "No single-review predictions recorded in this session yet. Analyze reviews in "
                "**Single Review Analysis** (or upload a CSV in **Batch CSV Analysis**) to populate "
                "live trends and word clouds.",
                title="No live predictions yet",
                icon=":material/timeline:",
            )
            render_model_diagnostics_section(bundle)
            return
        live_df = pd.DataFrame(history).rename(columns={"Review #": "Sequence"})

    filtered_live = live_df[live_df["Sentiment"].isin(active_raw_labels)].copy()
    if filtered_live.empty:
        st.info(
            "No live predictions match the selected sentiment filter.",
            title="No matching predictions",
            icon=":material/filter_alt_off:",
        )
        return

    total_live = len(filtered_live)
    live_counts = filtered_live["Sentiment"].value_counts()
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Scored Reviews", f"{total_live:,}", border=True, height="stretch")
    for idx, lbl in enumerate(supported_labels[:3], start=1):
        st_style = get_sentiment_style(lbl)
        cnt = int(live_counts.get(lbl, 0))
        pct = cnt / total_live * 100.0
        kpi_cols[idx].metric(
            st_style["display"],
            f"{cnt:,} ({pct:.1f}%)",
            border=True,
            height="stretch",
        )

    filtered_live["Sentiment Label"] = filtered_live["Sentiment"].map(
        lambda s: get_sentiment_style(s)["display"]
    )

    trend_col1, trend_col2 = st.columns(2, gap="medium")
    with trend_col1:
        with st.container(border=True, height="stretch"):
            st.markdown("**Cumulative Sentiment Share Trend**")
            st.caption("Running proportion of each sentiment class as reviews are scored.")
            ordered = filtered_live.sort_values("Sequence").reset_index(drop=True)
            cum_rows = []
            running_counts: dict[str, int] = {lbl: 0 for lbl in supported_labels}
            for step_i, s_lbl in enumerate(ordered["Sentiment"], start=1):
                if s_lbl in running_counts:
                    running_counts[s_lbl] += 1
                for lbl in supported_labels:
                    cum_rows.append(
                        {
                            "Sequence": step_i,
                            "Sentiment Label": get_sentiment_style(lbl)["display"],
                            "Cumulative Share": running_counts[lbl] / step_i,
                        }
                    )
            cum_df = pd.DataFrame(cum_rows)
            cum_chart = (
                alt.Chart(cum_df)
                .mark_line(point=len(ordered) <= 30, strokeWidth=2.5)
                .encode(
                    x=alt.X("Sequence:Q", title="Review Sequence #"),
                    y=alt.Y(
                        "Cumulative Share:Q",
                        axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1]),
                        title="Cumulative Share",
                    ),
                    color=alt.Color(
                        "Sentiment Label:N",
                        scale=alt.Scale(domain=color_domain, range=color_range),
                        title="Sentiment",
                    ),
                    tooltip=[
                        alt.Tooltip("Sequence:Q", title="Review #"),
                        alt.Tooltip("Sentiment Label:N", title="Sentiment"),
                        alt.Tooltip("Cumulative Share:Q", format=".1%"),
                    ],
                )
                .properties(height=260)
            )
            c1_kwargs: dict[str, Any] = {}
            if _supports_param(st.altair_chart, "alt"):
                c1_kwargs["alt"] = "Line chart tracking cumulative sentiment shares across scored reviews"
            st.altair_chart(cum_chart, **c1_kwargs)

    with trend_col2:
        with st.container(border=True, height="stretch"):
            st.markdown("**Prediction Confidence Trend**")
            st.caption("Model confidence trajectory across analyzed reviews.")
            conf_df = filtered_live.dropna(subset=["Confidence (%)"]).sort_values("Sequence")
            if conf_df.empty:
                st.info(
                    "Confidence scores are unavailable because the loaded pipeline does not expose `predict_proba`.",
                    title="Label-only mode",
                    icon=":material/info:",
                )
            else:
                conf_line = (
                    alt.Chart(conf_df)
                    .mark_line(color="#94A3B8", strokeDash=[4, 3])
                    .encode(
                        x=alt.X("Sequence:Q", title="Review Sequence #"),
                        y=alt.Y(
                            "Confidence (%):Q",
                            scale=alt.Scale(domain=[0, 100]),
                            title="Confidence (%)",
                        ),
                    )
                )
                conf_pts = (
                    alt.Chart(conf_df)
                    .mark_circle(size=80)
                    .encode(
                        x=alt.X("Sequence:Q"),
                        y=alt.Y("Confidence (%):Q"),
                        color=alt.Color(
                            "Sentiment Label:N",
                            scale=alt.Scale(domain=color_domain, range=color_range),
                            title="Sentiment",
                        ),
                        tooltip=[
                            alt.Tooltip("Sequence:Q", title="Review #"),
                            alt.Tooltip("Sentiment Label:N", title="Sentiment"),
                            alt.Tooltip("Confidence (%):Q", format=".1f"),
                        ],
                    )
                )
                conf_chart = (conf_line + conf_pts).properties(height=260)
                c2_kwargs: dict[str, Any] = {}
                if _supports_param(st.altair_chart, "alt"):
                    c2_kwargs["alt"] = "Confidence trend chart across scored reviews"
                st.altair_chart(conf_chart, **c2_kwargs)

    render_wordcloud_and_keywords(
        filtered_live["Review Text"].astype(str).tolist(),
        active_raw_labels,
        supported_labels,
    )
    render_model_diagnostics_section(bundle)


def main() -> None:
    """Configure page chrome, load cached model artifacts, and render UI sections."""
    st.set_page_config(
        page_title="Product Sentiment Analysis",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    bundle: dict[str, Any] | None = None
    load_error: Exception | None = None
    try:
        bundle = load_model_bundle(str(PIPELINE_PATH), str(METADATA_PATH))
    except Exception as exc:
        load_error = exc

    render_sidebar(bundle, load_error)

    if load_error is not None or bundle is None:
        st.title(":material/analytics: PRODUCT SENTIMENT ANALYSIS")
        st.markdown(
            "**Understand customer opinions. Discover product sentiment. Make better decisions.**"
        )
        st.error(
            f"{load_error}\n\n"
            "Verify that `sentiment_pipeline.joblib`, `predict.py`, and `model_metadata.json` "
            f"are present in `{MODEL_DIR}` (or alongside `app.py`) and all dependencies from "
            "`requirements.txt` are installed.",
            title="Unable to load trained sentiment model",
            icon=":material/error:",
        )
        return

    if bundle.get("metadata_warning"):
        st.warning(
            bundle["metadata_warning"],
            title="Metadata notice",
            icon=":material/info:",
        )

    render_intro_section(bundle)

    single_mode = ":material/rate_review: Single Review Analysis"
    batch_mode = ":material/table_chart: Batch CSV Analysis"
    dashboard_mode = ":material/dashboard: Sentiment Dashboard"
    active_mode = st.segmented_control(
        "Workspace view",
        options=[single_mode, batch_mode, dashboard_mode],
        default=single_mode,
        required=True,
        key="workspace_mode",
        label_visibility="collapsed",
    )
    if active_mode == batch_mode:
        render_batch_analysis_tab(bundle)
    elif active_mode == dashboard_mode:
        render_dashboard_tab(bundle)
    else:
        render_single_review_tab(bundle)


main()
