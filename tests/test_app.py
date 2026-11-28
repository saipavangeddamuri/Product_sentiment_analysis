"""Automated UI and model integration tests for Review project/Streamlit/app.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

STREAMLIT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = STREAMLIT_DIR / "app.py"
MODEL_DIR = (
    STREAMLIT_DIR
    if (STREAMLIT_DIR / "predict.py").exists() and (STREAMLIT_DIR / "sentiment_pipeline.joblib").exists()
    else STREAMLIT_DIR.parent / "model"
)
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import predict  # noqa: E402

METADATA_PATH = MODEL_DIR / "model_metadata.json"


def test_app_loads_without_exception_and_shows_title() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    assert not at.exception
    assert not at.error
    assert any("PRODUCT SENTIMENT ANALYSIS" in t.value for t in at.title)
    assert any("Understand customer opinions" in m.value for m in at.markdown)


def test_empty_and_whitespace_review_validation() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()

    at.button(key="analyze_single_btn").click().run()
    assert not at.exception
    assert at.warning
    assert at.session_state["single_result"] is None

    at.text_area(key="single_review").set_value("    \n\t  ")
    at.button(key="analyze_single_btn").click().run()
    assert not at.exception
    assert at.warning
    assert at.session_state["single_result"] is None


def test_real_model_predictions_match_predict_py_and_log_history() -> None:
    samples = [
        ("Love this jacket", "Amazing quality, super soft fabric, and fits perfectly!"),
        ("Terrible purchase", "Cheap material, ripped after one wash, and completely unwearable."),
        ("Mixed feelings", "The color is pretty, but the sizing runs awkwardly small around the shoulders."),
    ]
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    supported_labels = set(metadata["supported_labels"])

    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    for title, review in samples:
        expected = predict.predict_sentiment_with_confidence(review, title=title)
        at.text_input(key="single_title").set_value(title)
        at.text_area(key="single_review").set_value(review)
        at.button(key="analyze_single_btn").click().run()

        assert not at.exception
        assert not at.error
        result = at.session_state["single_result"]
        assert result is not None
        assert result["sentiment"] in supported_labels
        assert result["sentiment"] == expected["sentiment"]
        assert abs(result["confidence"] - expected["confidence"]) < 1e-9
        assert result["probabilities"] == expected["probabilities"]
        assert result["submitted_review"] == predict.normalize_text(review)
        assert result["submitted_title"] == predict.normalize_text(title)
        assert result["explanation"]["supported"] is True
        assert result["explanation"]["matched_terms"] > 0

    assert len(at.session_state["analysis_history"]) == len(samples)


def test_borderline_short_review_shows_advisory_and_token_drivers() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.text_area(key="single_review").set_value("Good product")
    at.button(key="analyze_single_btn").click().run()

    assert not at.exception
    assert not at.error
    assert at.warning  # Borderline / low-confidence advisory surfaced
    result = at.session_state["single_result"]
    assert result is not None
    assert result["explanation"]["matched_terms"] == 2
    assert len(result["explanation"]["drivers"]) == 2


def test_clear_button_resets_inputs_and_result() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.text_input(key="single_title").set_value("Nice sweater")
    at.text_area(key="single_review").set_value("Very comfortable and warm.")
    at.button(key="analyze_single_btn").click().run()
    assert at.session_state["single_result"] is not None

    at.button(key="clear_single_btn").click().run()
    assert not at.exception
    assert at.session_state["single_title"] == ""
    assert at.session_state["single_review"] == ""
    assert at.session_state["single_result"] is None
    assert at.session_state["single_validation_error"] is None


def test_confidence_hidden_when_pipeline_lacks_predict_proba() -> None:
    import streamlit as st

    class LabelOnlyPipeline:
        classes_ = ["negative", "neutral", "positive"]

        def predict(self, texts):
            return ["positive" for _ in texts]

    st.cache_resource.clear()
    try:
        with (
            patch("predict.load_pipeline", return_value=LabelOnlyPipeline()),
            patch("predict.predict_sentiment", return_value="positive"),
        ):
            at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
            at.text_area(key="single_review").set_value("Very reliable product.")
            at.button(key="analyze_single_btn").click().run()

            assert not at.exception
            assert not at.error
            metric_labels = [m.label for m in at.metric]
            assert "Predicted Class" in metric_labels
            assert "Confidence" not in metric_labels
            assert at.session_state["single_result"]["confidence"] is None
            assert at.session_state["single_result"]["probabilities"] is None
    finally:
        st.cache_resource.clear()


def test_batch_csv_analysis_with_valid_and_empty_rows() -> None:
    csv_payload = (
        "Title,Review Text\n"
        "Awesome dress,Fits like a dream and lovely fabric!\n"
        "Missing body,\n"
        "Disappointing,Fell apart on the first wear and fabric is scratchy.\n"
    ).encode("utf-8")

    at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
    at.segmented_control(key="workspace_mode").set_value(
        ":material/table_chart: Batch CSV Analysis"
    ).run()
    assert not at.exception

    at.file_uploader(key="batch_csv_uploader").upload("reviews.csv", csv_payload).run()
    assert not at.exception

    at.button(key="run_batch_btn").click().run()
    assert not at.exception
    assert not at.error
    assert at.warning
    batch_df = at.session_state["batch_result_df"]
    assert batch_df is not None
    assert len(batch_df) == 2

    expected = predict.predict_batch_with_confidence(
        [
            "Fits like a dream and lovely fabric!",
            "Fell apart on the first wear and fabric is scratchy.",
        ],
        titles=["Awesome dress", "Disappointing"],
    )
    assert list(batch_df["predicted_sentiment"]) == [e["sentiment"] for e in expected]


def test_dashboard_renders_trends_wordcloud_and_clears_state() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()

    # Score two reviews so Live Session History has data for trends & word cloud
    at.text_area(key="single_review").set_value("Love the soft dress fabric and comfortable fit.")
    at.button(key="analyze_single_btn").click().run()
    at.text_area(key="single_review").set_value("Terrible stitching, cheap material, awful fit.")
    at.button(key="analyze_single_btn").click().run()
    assert len(at.session_state["analysis_history"]) == 2

    # Switch to Sentiment Dashboard
    at.segmented_control(key="workspace_mode").set_value(
        ":material/dashboard: Sentiment Dashboard"
    ).run()
    assert not at.exception
    assert not at.error
    assert len(at.get("vega_lite_chart")) >= 3  # Trend charts, keyword chart, confusion matrix

    # Switch dashboard source to Live Session History
    at.segmented_control(key="dashboard_source").set_value("Live Session History").run()
    assert not at.exception
    assert not at.error
    assert len(at.get("vega_lite_chart")) >= 3  # Cumulative trend, confidence trend, keywords

    # Click Clear Dashboard button and verify history & result reset cleanly
    at.button(key="clear_dashboard_btn").click().run()
    assert not at.exception
    assert at.session_state["analysis_history"] == []
    assert at.session_state["single_result"] is None
    assert at.session_state["batch_result_df"] is None


def test_missing_model_file_shows_graceful_error() -> None:
    import streamlit as st

    st.cache_resource.clear()
    try:
        with patch("predict.load_pipeline", side_effect=FileNotFoundError("Missing sentiment_pipeline.joblib")):
            at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
            assert not at.exception
            assert at.error
    finally:
        st.cache_resource.clear()
