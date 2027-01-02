"""
Week 1 — Face Detection & Cropping with MediaPipe.

Uses MediaPipe Tasks `FaceDetector` (BlazeFace short-range TFLite model) to:
1. Detect zero, one, or multiple faces in an image or video frame.
2. Draw bounding boxes and confidence scores on an annotated copy.
3. Crop each detected face with optional padding and safe boundary clamping.
4. Handle frames/images where no face is detected gracefully.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"


@dataclass
class DetectedFace:
    """Bounding box, confidence, and cropped face image (BGR)."""

    face_index: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) with padding applied
    confidence: float
    crop_bgr: np.ndarray


def ensure_face_detector_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the official MediaPipe BlazeFace model if not already present."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, str(path))
    return path


class MediaPipeFaceDetector:
    """Wrapper around MediaPipe FaceDetector for images and video frames."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.7,
        padding_ratio: float = 0.2,
    ) -> None:
        resolved_model = ensure_face_detector_model(model_path)
        self.padding_ratio = max(0.0, padding_ratio)

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(options)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def __enter__(self) -> "MediaPipeFaceDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def detect_and_crop(self, image_bgr: np.ndarray) -> tuple[List[DetectedFace], np.ndarray]:
        """
        Detect faces in a BGR image, draw bounding boxes on a copy, and return crops.

        Returns:
            (detected_faces, annotated_bgr)
            If no face is detected, `detected_faces` is an empty list `[]`.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        result = self._detector.detect(mp_image)
        annotated = image_bgr.copy()
        faces: List[DetectedFace] = []

        if not result.detections:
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
            return faces, annotated

        for idx, detection in enumerate(result.detections):
            bbox = detection.bounding_box
            score = float(detection.categories[0].score) if detection.categories else 0.0

            pad_w = int(bbox.width * self.padding_ratio)
            pad_h = int(bbox.height * self.padding_ratio)

            x1 = max(0, bbox.origin_x - pad_w)
            y1 = max(0, bbox.origin_y - pad_h)
            x2 = min(width, bbox.origin_x + bbox.width + pad_w)
            y2 = min(height, bbox.origin_y + bbox.height + pad_h)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = image_bgr[y1:y2, x1:x2].copy()
            faces.append(
                DetectedFace(
                    face_index=idx,
                    bbox=(x1, y1, x2, y2),
                    confidence=round(score, 4),
                    crop_bgr=crop,
                )
            )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"Face {idx + 1}: {score:.2%}"
            text_y = max(22, y1 - 10)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

        return faces, annotated
