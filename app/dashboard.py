"""Streamlit dashboard for the medical AI captioning demo."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import DEFAULT_CHEST_XRAY_WEIGHTS, HF_TOKEN_ENV
from app.inference import analyze_image


st.set_page_config(page_title="Medical AI Captioning", page_icon="X", layout="wide")


def main() -> None:
    st.title("Medical AI Captioning")
    st.caption("Chest X-ray anomaly detection and cautious report generation")

    with st.sidebar:
        st.header("Model")
        weights_path = st.text_input("YOLO weights", value=str(DEFAULT_CHEST_XRAY_WEIGHTS))
        conf = st.slider("Detection threshold", min_value=0.05, max_value=0.90, value=0.25, step=0.05)
        use_medgemma = st.checkbox("Try MedGemma if available", value=True)
        st.divider()
        st.write("MedGemma status")
        st.info(_medgemma_status(use_medgemma))
        st.write("Limitations")
        st.warning(
            "Demo only. The detector was trained on VinBigData chest X-rays and is not validated for clinical deployment."
        )

    uploaded = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        st.info("Upload a chest X-ray image to run the analysis.")
        _show_reference_assets()
        _disclaimer()
        return

    suffix = Path(uploaded.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(uploaded.getbuffer())
        image_path = Path(temp.name)

    original_col, annotated_col = st.columns(2)
    with original_col:
        st.subheader("Original Image")
        st.image(str(image_path), use_container_width=True)

    if st.button("Run Analysis", type="primary"):
        with st.spinner("Running YOLO detection and generating report..."):
            try:
                result = analyze_image(
                    image_path,
                    weights_path=weights_path,
                    confidence_threshold=conf,
                    prefer_medgemma=use_medgemma,
                )
            except Exception as exc:
                st.error(f"Analysis could not run: {exc}")
                _disclaimer()
                return

        with annotated_col:
            st.subheader("Annotated Image")
            st.image(result["annotated_image"], use_container_width=True)

        st.subheader("Findings")
        detections = result["detections"]
        if detections:
            st.dataframe(
                detections,
                use_container_width=True,
                column_config={
                    "confidence": st.column_config.ProgressColumn(
                        "confidence",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.2f",
                    )
                },
            )
        else:
            st.success("No localized finding was returned above the selected threshold.")

        st.subheader("Generated Report")
        report_text = Path(result["report"]).read_text(encoding="utf-8")
        st.text_area("Report", value=report_text, height=360)
        st.download_button("Download Report", report_text, file_name=Path(result["report"]).name)
        st.caption(f"Generator: {result['generator']} | {result['status']}")
        _disclaimer()


def _medgemma_status(use_medgemma: bool) -> str:
    import os

    if not use_medgemma:
        return "Disabled; rule-based reports will be used."
    if not os.getenv(HF_TOKEN_ENV):
        return "HF_TOKEN is not set; rule-based fallback will be used."
    return "HF_TOKEN detected; the app will try MedGemma and fall back automatically if needed."


def _show_reference_assets() -> None:
    preview = Path("docs/screenshots/example_prediction.jpg")
    if preview.exists():
        st.subheader("Dashboard Preview")
        st.image(str(preview), caption="Reused validation prediction artifact", use_container_width=True)


def _disclaimer() -> None:
    st.divider()
    st.error(
        "Medical disclaimer: this is an AI demo, not a diagnostic system. "
        "All outputs require review and confirmation by a qualified radiologist."
    )


if __name__ == "__main__":
    main()
