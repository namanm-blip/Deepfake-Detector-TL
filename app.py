"""
Week 2 — Image Deepfake Detection Streamlit Web App.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import streamlit as st

from src.deepfake_classifier import DEFAULT_MODEL_ID, SUPPORTED_MODELS, DeepfakeClassifier
from src.face_detector import MediaPipeFaceDetector
from src.image_pipeline import analyze_image_bgr, load_image_from_bytes

st.set_page_config(
    page_title="Deepfake Detector — Week 2 MVP",
    page_icon="🕵️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading MediaPipe Face Detector...")
def get_face_detector(min_confidence: float) -> MediaPipeFaceDetector:
    return MediaPipeFaceDetector(min_detection_confidence=min_confidence, padding_ratio=0.2)


@st.cache_resource(show_spinner="Loading Hugging Face Deepfake Classifier...")
def get_classifier(model_id: str) -> DeepfakeClassifier:
    return DeepfakeClassifier(model_id=model_id)


def main() -> None:
    st.title("Deepfake Image Detector (Week 2 MVP)")
    st.caption(
        "Pipeline: Input Image -> MediaPipe Face Detection & Cropping -> "
        "Pre-trained ViT Classifier -> Real vs. AI-Manipulated Confidence Scores"
    )

    with st.sidebar:
        st.header("Settings")
        model_id = st.selectbox(
            "Pre-trained Hugging Face Model",
            options=list(SUPPORTED_MODELS.keys()),
            index=0,
            help="Choose the Hugging Face image classification model used for inference.",
        )
        st.info(SUPPORTED_MODELS[model_id])

        min_confidence = st.slider(
            "MediaPipe Face Confidence Threshold",
            min_value=0.3,
            max_value=0.95,
            value=0.7,
            step=0.05,
        )

        st.divider()
        st.markdown(
            "**Model Note:** Pre-trained detectors reflect their training dataset "
            "and should not be treated as 100% foolproof on all generators."
        )

    input_mode = st.radio(
        "Choose Input Source",
        options=["Upload an Image", "Use Built-in Sample Image"],
        horizontal=True,
    )

    image_bytes: bytes | None = None
    source_name = ""

    if input_mode == "Upload an Image":
        uploaded = st.file_uploader(
            "Upload a face image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image_bytes = uploaded.read()
            source_name = uploaded.name
    else:
        sample_options = {
            "Sample Portrait (1 Face)": Path("samples/inputs/sample_portrait.jpg"),
            "Multi-Face Sample (2 Faces)": Path("samples/inputs/multi_face_sample.jpg"),
            "No-Face Sample (Apple)": Path("samples/inputs/no_face_sample.jpg"),
        }
        available = {label: p for label, p in sample_options.items() if p.exists()}
        if not available:
            st.warning("No sample images found under `samples/inputs/`.")
        else:
            choice = st.selectbox("Select a sample image", options=list(available.keys()))
            chosen_path = available[choice]
            image_bytes = chosen_path.read_bytes()
            source_name = chosen_path.name

    if image_bytes is None:
        st.info("Upload an image or select a built-in sample above to run deepfake detection.")
        return

    try:
        image_bgr = load_image_from_bytes(image_bytes)
    except ValueError as err:
        st.error(f"Could not process '{source_name}': {err} Please upload a valid image file.")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    detector = get_face_detector(min_confidence)
    classifier = get_classifier(model_id)

    with st.spinner("Detecting faces and running deepfake inference..."):
        result = analyze_image_bgr(image_bgr, detector=detector, classifier=classifier)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Uploaded Image")
        st.image(image_rgb, caption=f"{source_name} ({image_rgb.shape[1]}x{image_rgb.shape[0]})", width="stretch")

    with col_right:
        st.subheader("Face Detection & Prediction Overlay")
        st.image(result.annotated_rgb, caption="Annotated Output", width="stretch")

    st.divider()

    if result.status == "no_face_detected":
        st.warning(
            "No face was detected in this image at the current confidence threshold "
            f"({min_confidence:.2f}). Try uploading a clearer face photo or lowering the threshold in the sidebar."
        )
        return

    st.subheader(f"Overall Image Verdict: {result.overall_label}")
    score_cols = st.columns(3)
    score_cols[0].metric("Faces Detected", str(result.faces_detected))
    score_cols[1].metric("Real Confidence", f"{result.overall_real_score:.2%}")
    score_cols[2].metric("AI-Manipulated Confidence", f"{result.overall_fake_score:.2%}")

    st.progress(result.overall_real_score, text=f"Real: {result.overall_real_score:.2%}")
    st.progress(result.overall_fake_score, text=f"AI-Manipulated: {result.overall_fake_score:.2%}")

    st.subheader("Extracted Face(s) & Per-Face Breakdown")
    face_cols = st.columns(min(3, len(result.face_results)))

    for idx, face in enumerate(result.face_results):
        col = face_cols[idx % len(face_cols)]
        with col:
            st.image(
                face.crop_rgb,
                caption=f"Face #{face.face_index + 1} (MediaPipe det: {face.detection_confidence:.1%})",
                width="stretch",
            )
            if face.prediction.label == "Real":
                st.success(f"Prediction: **Real** ({face.prediction.real_score:.2%})")
            else:
                st.error(f"Prediction: **AI-Manipulated** ({face.prediction.fake_score:.2%})")

            st.write(f"- Real score: `{face.prediction.real_score:.2%}`")
            st.write(f"- AI-Manipulated score: `{face.prediction.fake_score:.2%}`")

            with st.expander(f"Inspect raw logits & softmax (Face #{face.face_index + 1})"):
                st.json(
                    {
                        "model_id": result.model_id,
                        "raw_label": face.prediction.raw_label,
                        "raw_logits": face.prediction.raw_logits,
                        "raw_softmax_scores": face.prediction.raw_scores,
                    }
                )


if __name__ == "__main__":
    main()
