"""Reusable prediction module for the Product Review Sentiment Analyzer.

Independent of any UI framework (e.g., Streamlit). Loads the pre-trained
Scikit-learn pipeline once and provides single-review and batch inference.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_PIPELINE_PATH = MODEL_DIR / "sentiment_pipeline.joblib"
DEFAULT_METADATA_PATH = MODEL_DIR / "model_metadata.json"
VALID_LABELS = ("negative", "neutral", "positive")


def _is_missing_value(value: Any) -> bool:
    """Check whether a value is None, NaN, or pandas NA without requiring pandas."""
    if value is None:
        return True
    if type(value).__name__ == "NAType":
        return True
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return math.isnan(float(value))
    return False


def normalize_text(text: Any) -> str:
    """Collapse repeated whitespace while preserving casing, punctuation, and negations."""
    if _is_missing_value(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def validate_review_text(review: Any, index: Optional[int] = None) -> str:
    """Validate that a single review is a non-empty string and return normalized text."""
    prefix = f"Review at index {index}" if index is not None else "Review"
    if _is_missing_value(review):
        raise ValueError(f"{prefix} cannot be empty or missing.")
    if not isinstance(review, str):
        raise ValueError(f"{prefix} must be a string, got {type(review).__name__}.")
    cleaned = normalize_text(review)
    if not cleaned:
        raise ValueError(f"{prefix} cannot be empty or whitespace only.")
    return cleaned


def prepare_input_text(review: str, title: Optional[str] = None) -> str:
    """Construct the model input string identically to training.

    Combines an optional review title with the review body when present, and
    safely treats missing/empty titles as an empty string.
    """
    cleaned_review = normalize_text(review)
    cleaned_title = normalize_text(title)
    if cleaned_title:
        return f"{cleaned_title} {cleaned_review}".strip()
    return cleaned_review


@lru_cache(maxsize=4)
def load_pipeline(model_path: Optional[str | Path] = None):
    """Load and cache the trained Scikit-learn sentiment pipeline from disk."""
    path = Path(model_path) if model_path is not None else DEFAULT_PIPELINE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained sentiment pipeline not found at '{path}'. "
            "Run train_model.py first to train and save the model."
        )
    return joblib.load(path)


@lru_cache(maxsize=4)
def load_metadata(metadata_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load and cache model metadata JSON if available."""
    path = Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA_PATH
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _build_prepared_inputs(
    reviews: Sequence[str],
    titles: Optional[Sequence[Optional[str]]] = None,
    model_path: Optional[str | Path] = None,
) -> list[str]:
    """Validate a sequence of reviews (and optional titles) and format model inputs."""
    if reviews is None or isinstance(reviews, (str, bytes)):
        raise ValueError("reviews must be a list or sequence of review strings.")

    reviews_list = list(reviews)
    if not reviews_list:
        return []

    if titles is not None:
        if isinstance(titles, (str, bytes)):
            raise ValueError("titles must be a sequence matching reviews, or None.")
        titles_list = list(titles)
        if len(titles_list) != len(reviews_list):
            raise ValueError(
                f"Length mismatch: got {len(reviews_list)} reviews and {len(titles_list)} titles."
            )
    else:
        titles_list = [None] * len(reviews_list)

    metadata_path = (
        Path(model_path).resolve().parent / "model_metadata.json"
        if model_path is not None
        else DEFAULT_METADATA_PATH
    )
    metadata = load_metadata(metadata_path)
    use_title = metadata.get("input_configuration", "title_and_review") == "title_and_review"

    prepared: list[str] = []
    for idx, (review, title) in enumerate(zip(reviews_list, titles_list)):
        cleaned_review = validate_review_text(review, index=idx)
        if use_title:
            prepared.append(prepare_input_text(cleaned_review, title))
        else:
            prepared.append(cleaned_review)
    return prepared


def predict_sentiment(
    review: str,
    title: Optional[str] = None,
    model_path: Optional[str | Path] = None,
) -> str:
    """Predict sentiment ('positive', 'negative', or 'neutral') for one review."""
    results = predict_batch([review], titles=[title] if title is not None else None, model_path=model_path)
    return results[0]


def predict_batch(
    reviews: Sequence[str],
    titles: Optional[Sequence[Optional[str]]] = None,
    model_path: Optional[str | Path] = None,
) -> list[str]:
    """Predict sentiment labels for a sequence of reviews, preserving input order."""
    prepared = _build_prepared_inputs(reviews, titles=titles, model_path=model_path)
    if not prepared:
        return []
    pipeline = load_pipeline(model_path)
    preds = pipeline.predict(prepared)
    return [str(label).strip().lower() for label in preds]


def predict_sentiment_with_confidence(
    review: str,
    title: Optional[str] = None,
    model_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Predict sentiment and class probabilities for one review.

    Probabilities come from the classifier's native predict_proba() (Logistic
    Regression softmax probabilities trained with balanced class weights).
    """
    return predict_batch_with_confidence(
        [review],
        titles=[title] if title is not None else None,
        model_path=model_path,
    )[0]


def predict_batch_with_confidence(
    reviews: Sequence[str],
    titles: Optional[Sequence[Optional[str]]] = None,
    model_path: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """Predict sentiment labels and class probability distributions for a batch."""
    prepared = _build_prepared_inputs(reviews, titles=titles, model_path=model_path)
    if not prepared:
        return []
    pipeline = load_pipeline(model_path)
    if not hasattr(pipeline, "predict_proba"):
        raise RuntimeError(
            "Loaded pipeline does not expose calibrated predict_proba probabilities."
        )
    probs = pipeline.predict_proba(prepared)
    classes = [str(c).strip().lower() for c in pipeline.classes_]
    results: list[dict[str, Any]] = []
    for row_probs in probs:
        prob_map = {cls: float(p) for cls, p in zip(classes, row_probs)}
        best_idx = int(row_probs.argmax())
        results.append(
            {
                "sentiment": classes[best_idx],
                "confidence": float(row_probs[best_idx]),
                "probabilities": prob_map,
            }
        )
    return results
