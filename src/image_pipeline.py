"""
Week 2 — Integrated Image Deepfake Detection Pipeline:
Input Image -> Face Detection -> Face Cropping -> Preprocessing -> Deepfake Classification -> Prediction.

Handles:
- Single face images
- Multi-face images (detects and classifies each face independently)
- Images with no detectable face (returns clean status without crashing)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.deepfake_classifier import (
    DEFAULT_MODEL_ID,
    ClassificationPrediction,
    DeepfakeClassifier,
)
from src.face_detector import MediaPipeFaceDetector


@dataclass
class FaceAnalysisResult:
    """Detection + classification outcome for one detected face."""

    face_index: int
    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    crop_rgb: np.ndarray
    prediction: ClassificationPrediction


@dataclass
class ImageAnalysisResult:
    """Full pipeline result for a single input image."""

    model_id: str
    status: str  # "ok" or "no_face_detected"
    faces_detected: int
    overall_label: str
    overall_real_score: float
    overall_fake_score: float
    annotated_rgb: np.ndarray
    face_results: List[FaceAnalysisResult] = field(default_factory=list)


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray:
    """
    Decode raw uploaded bytes into an OpenCV BGR array.
    Raises ValueError if the file is corrupted or not a valid image.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is not None:
        return decoded

    # Fallback via Pillow for formats like WEBP/HEIC/PNG edge cases
    try:
        from io import BytesIO

        pil_img = Image.open(BytesIO(file_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc


def analyze_image_bgr(
    image_bgr: np.ndarray,
    detector: MediaPipeFaceDetector,
    classifier: DeepfakeClassifier,
) -> ImageAnalysisResult:
    """Run MediaPipe face detection + cropping + ViT deepfake classification."""
    detected_faces, _ = detector.detect_and_crop(image_bgr)
    annotated = image_bgr.copy()

    if not detected_faces:
        cv2.putText(
            annotated,
            "No face detected",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        return ImageAnalysisResult(
            model_id=classifier.model_id,
            status="no_face_detected",
            faces_detected=0,
            overall_label="No Face Detected",
            overall_real_score=0.0,
            overall_fake_score=0.0,
            annotated_rgb=cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            face_results=[],
        )

    face_results: List[FaceAnalysisResult] = []
    for face in detected_faces:
        pred = classifier.predict(face.crop_bgr)
        x1, y1, x2, y2 = face.bbox

        # Green box for Real, Red box for AI-Manipulated (BGR color space)
        color = (34, 197, 94) if pred.label == "Real" else (59, 59, 239)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        tag = f"Face {face.face_index + 1}: {pred.label} ({pred.confidence:.1%})"
        text_y = max(24, y1 - 10)
        cv2.putText(
            annotated,
            tag,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

        face_results.append(
            FaceAnalysisResult(
                face_index=face.face_index,
                bbox=face.bbox,
                detection_confidence=face.confidence,
                crop_rgb=cv2.cvtColor(face.crop_bgr, cv2.COLOR_BGR2RGB),
                prediction=pred,
            )
        )

    avg_real = sum(r.prediction.real_score for r in face_results) / len(face_results)
    avg_fake = sum(r.prediction.fake_score for r in face_results) / len(face_results)
    any_fake = any(r.prediction.label == "AI-Manipulated" for r in face_results)
    overall_label = "AI-Manipulated" if any_fake else "Real"

    return ImageAnalysisResult(
        model_id=classifier.model_id,
        status="ok",
        faces_detected=len(face_results),
        overall_label=overall_label,
        overall_real_score=round(avg_real, 4),
        overall_fake_score=round(avg_fake, 4),
        annotated_rgb=cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        face_results=face_results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 2: Image Deepfake Detection CLI")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID")
    parser.add_argument("--min-confidence", type=float, default=0.7, help="MediaPipe face threshold")
    parser.add_argument("--save-annotated", default=None, help="Optional output path for annotated image")
    args = parser.parse_args()

    image_bytes = Path(args.image).read_bytes()
    image_bgr = load_image_from_bytes(image_bytes)

    with MediaPipeFaceDetector(min_detection_confidence=args.min_confidence) as detector:
        classifier = DeepfakeClassifier(model_id=args.model)
        result = analyze_image_bgr(image_bgr, detector=detector, classifier=classifier)

    if args.save_annotated:
        out_path = Path(args.save_annotated)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(result.annotated_rgb, cv2.COLOR_RGB2BGR))

    payload = {
        "image": args.image,
        "model_id": result.model_id,
        "status": result.status,
        "faces_detected": result.faces_detected,
        "overall_label": result.overall_label,
        "overall_real_score": result.overall_real_score,
        "overall_fake_score": result.overall_fake_score,
        "faces": [
            {
                "face_index": f.face_index,
                "bbox": f.bbox,
                "detection_confidence": f.detection_confidence,
                "label": f.prediction.label,
                "real_score": f.prediction.real_score,
                "fake_score": f.prediction.fake_score,
                "raw_logits": f.prediction.raw_logits,
                "raw_scores": f.prediction.raw_scores,
            }
            for f in result.face_results
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
