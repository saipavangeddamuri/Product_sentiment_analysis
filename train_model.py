"""Training, evaluation, and reporting script for Product Review Sentiment Analyzer.

Loads the cleaned review dataset, performs exploratory checks, runs stratified
cross-validation comparing Experiment A (Review Text only) vs Experiment B
(Title + Review Text) across Logistic Regression, LinearSVC, and MultinomialNB,
tunes hyperparameters strictly on the training set, evaluates the winning
pipeline once on the untouched 20% test split, and saves model artifacts and
reports.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

try:
    from model.predict import normalize_text, prepare_input_text
except ImportError:
    from predict import normalize_text, prepare_input_text

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
SENTIMENT_CLASSES = ["negative", "neutral", "positive"]
EXCLUDED_FEATURES = [
    "Rating",
    "Recommended IND",
    "Positive Feedback Count",
    "Age",
    "Clothing ID",
    "Unnamed: 0",
    "Division Name",
    "Department Name",
    "Class Name",
]
RANDOM_STATE = 42


def resolve_dataset_path(explicit_path: str | Path | None = None) -> Path:
    """Locate cleaned_reviews dataset without creating duplicate dataset files."""
    if explicit_path is not None:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at '{path}'.")
        return path

    candidates = [
        PROJECT_ROOT / "Data" / "processed data" / "cleaned_reviews.csv.gz",
        PROJECT_ROOT / "Data" / "processed data" / "cleaned_reviews.csv",
        PROJECT_ROOT / "data" / "processed" / "cleaned_reviews.csv",
        PROJECT_ROOT / "data" / "processed" / "cleaned_reviews.csv.gz",
        MODEL_DIR / "data" / "processed" / "cleaned_reviews.csv",
        MODEL_DIR / "data" / "processed" / "cleaned_reviews.csv.gz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate cleaned_reviews.csv(.gz) in expected workspace/parent paths. "
        "Pass --data-path explicitly."
    )


def load_and_validate_dataset(data_path: Path) -> pd.DataFrame:
    """Load CSV, normalize Sentiment labels to lowercase, and validate schema."""
    df = pd.read_csv(data_path)
    required_cols = {"Review Text", "Title", "Sentiment"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    if df["Sentiment"].isna().any():
        raise ValueError("Dataset contains missing values in Sentiment column.")

    df["Sentiment"] = df["Sentiment"].astype(str).str.strip().str.lower()
    found_labels = set(df["Sentiment"].unique())
    expected_labels = set(SENTIMENT_CLASSES)
    if found_labels != expected_labels:
        raise ValueError(
            f"Unexpected Sentiment labels found: {sorted(found_labels)}. "
            f"Expected exactly {sorted(expected_labels)}."
        )

    if df["Review Text"].isna().any():
        raise ValueError("Dataset contains missing values in Review Text column.")

    return df


def generate_dataset_analysis(
    df: pd.DataFrame,
    data_path: Path,
    reports_dir: Path,
) -> str:
    """Compute dataset diagnostics, save sentiment bar chart, and write report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    char_lengths = df["Review Text"].astype(str).str.len()
    word_lengths = df["Review Text"].astype(str).str.split().str.len()
    empty_reviews = int((df["Review Text"].astype(str).str.strip() == "").sum())
    nonnull_empty_titles = int((df["Title"].dropna().astype(str).str.strip() == "").sum())
    exact_dupes = int(df.duplicated().sum())
    counts = df["Sentiment"].value_counts()
    pcts = df["Sentiment"].value_counts(normalize=True) * 100.0

    # Save sentiment distribution bar chart
    ordered_classes = ["positive", "neutral", "negative"]
    bar_counts = [int(counts[c]) for c in ordered_classes]
    bar_pcts = [float(pcts[c]) for c in ordered_classes]
    colors = ["#2E8B57", "#4682B4", "#CD5C5C"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    bars = ax.bar(
        [c.capitalize() for c in ordered_classes],
        bar_counts,
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
        width=0.58,
    )
    for bar, count, pct in zip(bars, bar_counts, bar_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 300,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Product Review Sentiment Distribution (n = 22,634)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Reviews", fontsize=11)
    ax.set_xlabel("Sentiment Class", fontsize=11)
    ax.set_ylim(0, max(bar_counts) * 1.16)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    chart_path = reports_dir / "sentiment_distribution.png"
    fig.savefig(chart_path)
    plt.close(fig)

    lines = [
        "================================================================",
        "PRODUCT REVIEW SENTIMENT ANALYZER - DATASET ANALYSIS REPORT",
        "================================================================",
        f"Dataset Path       : {data_path}",
        f"Dimensions         : {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"Exact Duplicate Rows: {exact_dupes}",
        f"Empty Review Texts : {empty_reviews}",
        f"Non-null Empty Titles: {nonnull_empty_titles}",
        "",
        "Columns & Data Types:",
    ]
    for col in df.columns:
        lines.append(f"  - {col:<24s} | dtype={str(df[col].dtype):<10s} | missing={int(df[col].isna().sum()):,}")

    lines.extend(["", "Sentiment Class Distribution (normalized lowercase):"])
    for cls in ordered_classes:
        lines.append(f"  - {cls:<10s}: {int(counts[cls]):>6,} ({pcts[cls]:6.2f}%)")

    lines.extend(
        [
            "",
            "Review Text Length Statistics:",
            f"  Characters: min={int(char_lengths.min())}, median={char_lengths.median():.1f}, "
            f"mean={char_lengths.mean():.2f}, p95={np.percentile(char_lengths, 95):.1f}, max={int(char_lengths.max())}",
            f"  Words     : min={int(word_lengths.min())}, median={word_lengths.median():.1f}, "
            f"mean={word_lengths.mean():.2f}, p95={np.percentile(word_lengths, 95):.1f}, max={int(word_lengths.max())}",
            "",
            "Word Count by Sentiment Class:",
        ]
    )
    for cls in ordered_classes:
        sub = word_lengths[df["Sentiment"] == cls]
        lines.append(
            f"  - {cls:<10s}: mean={sub.mean():.2f}, median={sub.median():.1f}, "
            f"min={int(sub.min())}, max={int(sub.max())}"
        )

    lines.extend(
        [
            "",
            "Leakage & Feature Exclusion Policy:",
            f"  Allowed Input Columns : Review Text (primary), Title (optional)",
            f"  Target Column         : Sentiment",
            f"  Excluded Columns      : {', '.join(EXCLUDED_FEATURES)}",
            "",
            "Sample Reviews per Class (random_state=42):",
        ]
    )
    for cls in ordered_classes:
        lines.append(f"\n  [{cls.upper()}]")
        samples = df[df["Sentiment"] == cls].sample(3, random_state=RANDOM_STATE)
        for idx, row in samples.iterrows():
            title_repr = normalize_text(row["Title"]) if pd.notna(row["Title"]) else "<MISSING TITLE>"
            review_snip = normalize_text(row["Review Text"])[:220]
            lines.append(f"    Row {idx}: Title={title_repr!r} | Review={review_snip!r}")

    lines.extend(["", f"Chart Saved: {chart_path}"])
    report_text = "\n".join(lines) + "\n"
    (reports_dir / "dataset_analysis.txt").write_text(report_text, encoding="utf-8")
    return report_text


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute overall and per-class evaluation metrics."""
    per_f1 = f1_score(y_true, y_pred, labels=SENTIMENT_CLASSES, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "negative_f1": float(per_f1[0]),
        "neutral_f1": float(per_f1[1]),
        "positive_f1": float(per_f1[2]),
    }


def evaluate_cv_candidates(
    X: np.ndarray,
    y: np.ndarray,
    skf: StratifiedKFold,
    vectorizer_factory,
    classifier_factories: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run leak-free 5-fold stratified CV fitting TF-IDF inside each training fold."""
    oof_preds = {name: np.empty(len(y), dtype=object) for name in classifier_factories}
    for tr_idx, va_idx in skf.split(X, y):
        vec = vectorizer_factory()
        X_tr = vec.fit_transform(X[tr_idx])
        X_va = vec.transform(X[va_idx])
        y_tr = y[tr_idx]
        for name, make_clf in classifier_factories.items():
            clf = make_clf()
            clf.fit(X_tr, y_tr)
            oof_preds[name][va_idx] = clf.predict(X_va)

    results = []
    for name, preds in oof_preds.items():
        row = {"name": name}
        row.update(compute_metrics(y, preds))
        results.append(row)
    return results


def build_candidate_specs() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Define baseline and tuned candidate specifications for CV comparison."""
    baseline_tfidf = lambda: TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=20000,
        min_df=2,
        sublinear_tf=True,
    )
    tuned_tfidf = lambda: TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 3),
        max_features=80000,
        min_df=2,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
    )

    baseline_clfs = {
        "LogReg (balanced, C=1.0)": lambda: LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "LogReg (unweighted, C=1.0)": lambda: LogisticRegression(
            C=1.0, max_iter=1000, class_weight=None, random_state=RANDOM_STATE
        ),
        "LinearSVC (balanced, C=1.0)": lambda: LinearSVC(
            C=1.0, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "LinearSVC (unweighted, C=1.0)": lambda: LinearSVC(
            C=1.0, class_weight=None, random_state=RANDOM_STATE
        ),
        "MultinomialNB (alpha=1.0, fit_prior=True)": lambda: MultinomialNB(
            alpha=1.0, fit_prior=True
        ),
    }

    tuned_specs = [
        {
            "label": "Tuned | Exp B | LogisticRegression (C=1.2, balanced)",
            "algorithm": "LogisticRegression",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"C": 1.2, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: LogisticRegression(
                C=1.2, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
        },
        {
            "label": "Tuned | Exp B | LogisticRegression (C=1.5, balanced)",
            "algorithm": "LogisticRegression",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"C": 1.5, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: LogisticRegression(
                C=1.5, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
        },
        {
            "label": "Tuned | Exp B | LogisticRegression (C=1.0, balanced)",
            "algorithm": "LogisticRegression",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", "random_state": RANDOM_STATE},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
        },
        {
            "label": "Tuned | Exp B | MultinomialNB (alpha=0.15, fit_prior=False)",
            "algorithm": "MultinomialNB",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"alpha": 0.15, "fit_prior": False},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: MultinomialNB(alpha=0.15, fit_prior=False),
        },
        {
            "label": "Tuned | Exp B | MultinomialNB (alpha=0.1, fit_prior=False)",
            "algorithm": "MultinomialNB",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"alpha": 0.1, "fit_prior": False},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: MultinomialNB(alpha=0.1, fit_prior=False),
        },
        {
            "label": "Tuned | Exp B | LinearSVC (C=0.2, balanced)",
            "algorithm": "LinearSVC",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"C": 0.2, "class_weight": "balanced", "random_state": RANDOM_STATE},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: LinearSVC(C=0.2, class_weight="balanced", random_state=RANDOM_STATE),
        },
        {
            "label": "Tuned | Exp B | LinearSVC (C=0.3, balanced)",
            "algorithm": "LinearSVC",
            "tfidf_params": tuned_tfidf().get_params(),
            "clf_params": {"C": 0.3, "class_weight": "balanced", "random_state": RANDOM_STATE},
            "make_vec": tuned_tfidf,
            "make_clf": lambda: LinearSVC(C=0.3, class_weight="balanced", random_state=RANDOM_STATE),
        },
    ]
    return {"baseline_tfidf": baseline_tfidf, "baseline_clfs": baseline_clfs}, tuned_specs


def save_model_comparison_chart(comparison_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Create a horizontal grouped comparison chart of CV Macro F1 and Accuracy."""
    df_plot = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=True)
    y_pos = np.arange(len(df_plot))
    height = 0.38

    fig, ax = plt.subplots(figsize=(12.8, max(6.4, 0.58 * len(df_plot))), dpi=150)
    ax.barh(y_pos - height / 2, df_plot["macro_f1"], height=height, label="Macro F1 (selection metric)", color="#2E86AB")
    ax.barh(y_pos + height / 2, df_plot["accuracy"], height=height, label="Accuracy", color="#A23B72", alpha=0.85)

    for idx, (_, row) in enumerate(df_plot.iterrows()):
        ax.text(row["macro_f1"] + 0.008, idx - height / 2, f"{row['macro_f1']:.4f}", va="center", fontsize=8.5, fontweight="bold")
        ax.text(row["accuracy"] + 0.008, idx + height / 2, f"{row['accuracy']:.4f}", va="center", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["label"], fontsize=9)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("5-Fold Stratified CV Score (80% Training Split)", fontsize=10.5)
    ax.set_title("Model & Feature Comparison (CV Macro F1 vs Accuracy)", fontsize=12.5, fontweight="bold", loc="left", pad=28)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_chart(cm: np.ndarray, out_path: Path) -> None:
    """Plot counts and row-normalized confusion matrix heatmap using Matplotlib."""
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall Rate", fontsize=9.5)

    tick_labels = [c.capitalize() for c in SENTIMENT_CLASSES]
    ax.set_xticks(np.arange(len(SENTIMENT_CLASSES)))
    ax.set_yticks(np.arange(len(SENTIMENT_CLASSES)))
    ax.set_xticklabels(tick_labels, fontsize=10.5)
    ax.set_yticklabels(tick_labels, fontsize=10.5)
    ax.set_xlabel("Predicted Sentiment", fontsize=11, labelpad=8)
    ax.set_ylabel("True Sentiment", fontsize=11, labelpad=8)
    ax.set_title("Untouched 20% Test Set Confusion Matrix", fontsize=12.5, fontweight="bold", pad=12)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            rate = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "#111111"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({rate:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10.5,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def collect_error_examples(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> list[str]:
    """Inspect representative misclassifications across key error categories."""
    err_df = test_df.copy()
    err_df["true_label"] = y_true
    err_df["pred_label"] = y_pred
    err_df["pred_conf"] = y_prob.max(axis=1)
    mistakes = err_df[err_df["true_label"] != err_df["pred_label"]]

    lines = [
        f"Total Misclassified Test Reviews: {len(mistakes):,} / {len(test_df):,} ({len(mistakes) / len(test_df) * 100:.2f}%)",
        "",
        "Error Pair Breakdown (True -> Predicted):",
    ]
    pair_counts = mistakes.groupby(["true_label", "pred_label"]).size().sort_values(ascending=False)
    for (t_lbl, p_lbl), cnt in pair_counts.items():
        lines.append(f"  - {t_lbl:<8s} -> {p_lbl:<8s}: {int(cnt):>4,} ({cnt / len(mistakes) * 100:5.2f}% of errors)")

    categories = [
        ("Positive vs Neutral (True=positive, Pred=neutral)", (mistakes["true_label"] == "positive") & (mistakes["pred_label"] == "neutral")),
        ("Neutral vs Positive (True=neutral, Pred=positive)", (mistakes["true_label"] == "neutral") & (mistakes["pred_label"] == "positive")),
        ("Negative vs Neutral (True=negative, Pred=neutral)", (mistakes["true_label"] == "negative") & (mistakes["pred_label"] == "neutral")),
        ("Neutral vs Negative (True=neutral, Pred=negative)", (mistakes["true_label"] == "neutral") & (mistakes["pred_label"] == "negative")),
        (
            "Negation / Mixed Contrast Cases (not/no/never/but/however)",
            mistakes["Review Text"].str.contains(r"\b(?:not|no|never|but|however|although)\b", case=False, regex=True),
        ),
    ]

    for title, mask in categories:
        sub = mistakes[mask].sort_values("pred_conf", ascending=False).head(3)
        lines.append(f"\n  [{title}] (total matching errors: {int(mask.sum())})")
        for idx, row in sub.iterrows():
            title_txt = normalize_text(row["Title"]) if pd.notna(row["Title"]) else "<MISSING>"
            rev_txt = normalize_text(row["Review Text"])[:210]
            lines.append(
                f"    Row {idx} | true={row['true_label']} pred={row['pred_label']} (conf={row['pred_conf']:.3f}) "
                f"| Title={title_txt!r} | Review={rev_txt!r}"
            )
    return lines


def run_training_pipeline(data_path: Path, reports_dir: Path, model_dir: Path) -> dict[str, Any]:
    """Execute full dataset validation, CV model selection, test evaluation, and saving."""
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate_dataset(data_path)
    generate_dataset_analysis(df, data_path, reports_dir)

    df["text_A"] = df["Review Text"].map(normalize_text)
    df["text_B"] = [prepare_input_text(r, t) for r, t in zip(df["Review Text"], df["Title"])]

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["Sentiment"],
        random_state=RANDOM_STATE,
    )

    y_train = train_df["Sentiment"].to_numpy(dtype=object)
    y_test = test_df["Sentiment"].to_numpy(dtype=object)
    X_train_A = train_df["text_A"].to_numpy(dtype=object)
    X_train_B = train_df["text_B"].to_numpy(dtype=object)
    X_test_B = test_df["text_B"].to_numpy(dtype=object)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base_bundle, tuned_specs = build_candidate_specs()

    comparison_rows: list[dict[str, Any]] = []
    # Baseline Experiment A vs Experiment B comparison
    for exp_label, X_exp in [("Exp A (Review Only)", X_train_A), ("Exp B (Title + Review)", X_train_B)]:
        rows = evaluate_cv_candidates(
            X_exp,
            y_train,
            skf,
            base_bundle["baseline_tfidf"],
            base_bundle["baseline_clfs"],
        )
        for r in rows:
            r["label"] = f"Base | {exp_label} | {r['name']}"
            r["experiment"] = exp_label
            comparison_rows.append(r)

    # Tuned candidate comparison on winning input configuration (Exp B)
    tuned_tfidf_factory = tuned_specs[0]["make_vec"]
    tuned_clf_factories = {spec["label"]: spec["make_clf"] for spec in tuned_specs}
    tuned_rows = evaluate_cv_candidates(
        X_train_B,
        y_train,
        skf,
        tuned_tfidf_factory,
        tuned_clf_factories,
    )
    tuned_by_label = {r["name"]: r for r in tuned_rows}
    for spec in tuned_specs:
        r = tuned_by_label[spec["label"]]
        r["label"] = spec["label"]
        r["experiment"] = "Exp B (Title + Review)"
        comparison_rows.append(r)

    # Select best candidate strictly by 5-fold CV Macro F1
    best_tuned_row = max(tuned_rows, key=lambda r: r["macro_f1"])
    best_spec = next(s for s in tuned_specs if s["label"] == best_tuned_row["name"])

    # Fit final pipeline on full 80% training split
    final_pipeline = Pipeline(
        [
            ("tfidf", best_spec["make_vec"]()),
            ("classifier", best_spec["make_clf"]()),
        ]
    )
    final_pipeline.fit(X_train_B, y_train)

    # Untouched 20% test set evaluation
    y_test_pred = final_pipeline.predict(X_test_B)
    y_test_prob = final_pipeline.predict_proba(X_test_B)
    test_metrics = compute_metrics(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred, labels=SENTIMENT_CLASSES)
    cls_report = classification_report(
        y_test,
        y_test_pred,
        labels=SENTIMENT_CLASSES,
        digits=4,
        zero_division=0,
    )

    # Save charts (include baseline Exp A vs Exp B balanced/MNB + all tuned models)
    chart_candidates = [
        r for r in comparison_rows
        if (
            r["label"].startswith("Base |")
            and ("(balanced," in r["label"] or "MultinomialNB" in r["label"])
        )
        or r["label"].startswith("Tuned |")
    ]
    model_cmp_path = reports_dir / "model_comparison.png"
    cm_path = reports_dir / "confusion_matrix.png"
    save_model_comparison_chart(chart_candidates, model_cmp_path)
    save_confusion_matrix_chart(cm, cm_path)

    # Save pipeline & metadata
    pipeline_path = model_dir / "sentiment_pipeline.joblib"
    joblib.dump(final_pipeline, pipeline_path)

    vocab_size = len(final_pipeline.named_steps["tfidf"].vocabulary_)
    metadata = {
        "model_name": f"TF-IDF + {best_spec['algorithm']}",
        "model_version": "1.0.0",
        "dataset_filename": data_path.name,
        "dataset_path": str(data_path),
        "total_records": int(len(df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "class_distribution_full": {
            cls: int((df["Sentiment"] == cls).sum()) for cls in SENTIMENT_CLASSES
        },
        "input_configuration": "title_and_review",
        "input_description": "Combines optional Title and Review Text with whitespace normalization; missing Title treated as empty string.",
        "excluded_columns": EXCLUDED_FEATURES,
        "supported_labels": SENTIMENT_CLASSES,
        "tfidf_configuration": {
            "lowercase": True,
            "ngram_range": [1, 3],
            "max_features": 80000,
            "min_df": 2,
            "sublinear_tf": True,
            "token_pattern": r"(?u)\b\w+(?:'\w+)?\b",
            "fitted_vocabulary_size": int(vocab_size),
        },
        "model_parameters": best_spec["clf_params"],
        "class_imbalance_strategy": "class_weight='balanced' inside LogisticRegression; no resampling applied to validation or test splits.",
        "probability_calibration_note": (
            "LogisticRegression provides native softmax probabilities via predict_proba(). "
            "Because class_weight='balanced' was used during training, probabilities reflect "
            "balanced class priors rather than empirical 77%/12.5%/10.5% priors."
        ),
        "cv_selection_metrics": {k: round(v, 4) for k, v in best_tuned_row.items() if isinstance(v, float)},
        "test_evaluation_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "confusion_matrix_labels": SENTIMENT_CLASSES,
        "confusion_matrix": cm.tolist(),
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = model_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Write model evaluation report
    eval_lines = [
        "================================================================",
        "PRODUCT REVIEW SENTIMENT ANALYZER - MODEL EVALUATION REPORT",
        "================================================================",
        f"Training Date (UTC) : {metadata['training_date_utc']}",
        f"Train / Test Split  : {len(train_df):,} train (80%) / {len(test_df):,} test (20%), stratified, random_state={RANDOM_STATE}",
        f"Validation Strategy : 5-Fold Stratified Cross-Validation on 80% training split",
        f"Selected Model      : {best_spec['label']}",
        f"Fitted Vocabulary   : {vocab_size:,} n-gram features",
        "",
        "--- 5-FOLD CV MODEL & FEATURE COMPARISON (80% TRAINING SET) ---",
    ]
    cmp_df = pd.DataFrame(comparison_rows)[
        ["label", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "negative_f1", "neutral_f1", "positive_f1"]
    ].sort_values("macro_f1", ascending=False)
    eval_lines.append(cmp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    eval_lines.extend(
        [
            "",
            "--- UNTOUCHED 20% TEST SET RESULTS (FINAL SELECTED MODEL) ---",
            f"Accuracy        : {test_metrics['accuracy']:.4f}",
            f"Macro Precision : {test_metrics['macro_precision']:.4f}",
            f"Macro Recall    : {test_metrics['macro_recall']:.4f}",
            f"Macro F1-score  : {test_metrics['macro_f1']:.4f}",
            f"Weighted F1     : {test_metrics['weighted_f1']:.4f}",
            "",
            "Classification Report (20% Test Set):",
            cls_report,
            "Confusion Matrix (rows=true [negative, neutral, positive], cols=predicted):",
            pd.DataFrame(cm, index=[f"true_{c}" for c in SENTIMENT_CLASSES], columns=[f"pred_{c}" for c in SENTIMENT_CLASSES]).to_string(),
            "",
            "--- MISCLASSIFICATION & ERROR ANALYSIS ---",
        ]
    )
    eval_lines.extend(collect_error_examples(test_df, y_test, y_test_pred, y_test_prob))
    eval_lines.extend(
        [
            "",
            "--- KNOWN LIMITATIONS ---",
            "1. Neutral class ambiguity: Rating-3 reviews often contain mixed praise and complaints "
            "(e.g., 'cute design, but poor fit'), creating natural lexical overlap with 2-star (negative) and 4-star (positive) reviews.",
            "2. Sarcasm & subtle irony: Linear bag-of-ngrams TF-IDF models weigh local n-grams independently and cannot reliably infer pragmatic sarcasm.",
            "3. Imbalanced class priors: Even with class_weight='balanced', minority classes (Negative 10.47%, Neutral 12.47%) remain harder to separate cleanly than Positive (77.06%).",
            "4. Missing titles at inference: When callers omit Title, the model relies purely on Review Text (supported by training with ~13.1% title-less rows).",
            "",
            f"Saved Pipeline : {pipeline_path}",
            f"Saved Metadata : {metadata_path}",
            f"Saved Charts   : {model_cmp_path}, {cm_path}",
        ]
    )
    eval_report_text = "\n".join(eval_lines) + "\n"
    (reports_dir / "model_evaluation.txt").write_text(eval_report_text, encoding="utf-8")

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the Product Review Sentiment Analyzer model.")
    parser.add_argument("--data-path", type=str, default=None, help="Path to cleaned_reviews.csv or .csv.gz")
    parser.add_argument("--reports-dir", type=str, default=str(DEFAULT_REPORTS_DIR), help="Directory for output reports and charts")
    parser.add_argument("--model-dir", type=str, default=str(MODEL_DIR), help="Directory for saved pipeline and metadata")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = resolve_dataset_path(args.data_path)
    metadata = run_training_pipeline(
        data_path=data_path,
        reports_dir=Path(args.reports_dir),
        model_dir=Path(args.model_dir),
    )
    print("Training and evaluation complete.")
    print(f"Selected Model : {metadata['model_name']}")
    print(f"CV Metrics     : {metadata['cv_selection_metrics']}")
    print(f"Test Metrics   : {metadata['test_evaluation_metrics']}")


if __name__ == "__main__":
    main()
