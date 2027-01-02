"""
Week 2 — Pre-Trained Deepfake Classifier (Hugging Face Transformers + PyTorch).

Loads a pre-trained image classification model from Hugging Face Model Hub,
runs inference on cropped RGB faces, computes logits -> softmax probabilities,
and returns standardized Real vs. AI-Manipulated confidence scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"

SUPPORTED_MODELS: Dict[str, str] = {
    "prithivMLmods/Deep-Fake-Detector-v2-Model": (
        "ViT-Base (google/vit-base-patch16-224-in21k) fine-tuned on Realism vs. Deepfake"
    ),
    "dima806/deepfake_vs_real_image_detection": (
        "ViT-Base (google/vit-base-patch16-224-in21k) fine-tuned on Real vs. Fake faces"
    ),
}

_REAL_KEYWORDS = ("real", "realism", "authentic", "human")
_FAKE_KEYWORDS = ("fake", "deepfake", "ai", "manipulated", "synthetic")


@dataclass
class ClassificationPrediction:
    """Standardized prediction output for a single cropped face."""

    label: str  # "Real" or "AI-Manipulated"
    real_score: float
    fake_score: float
    confidence: float
    raw_label: str
    raw_logits: List[float]
    raw_scores: Dict[str, float]


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_pil_rgb(image: Image.Image | np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR array or PIL Image into an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR array, got shape {image.shape}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    raise TypeError(f"Unsupported image type: {type(image)}")


def _map_scores_to_real_fake(raw_scores: Dict[str, float]) -> tuple[float, float]:
    """
    Map model-specific class names (e.g., Realism/Deepfake or Real/Fake)
    onto unified (real_score, fake_score) probabilities.
    """
    real_score = 0.0
    fake_score = 0.0

    for label, prob in raw_scores.items():
        lowered = label.strip().lower()
        if any(k in lowered for k in _FAKE_KEYWORDS):
            fake_score += prob
        elif any(k in lowered for k in _REAL_KEYWORDS):
            real_score += prob

    total = real_score + fake_score
    if total > 0:
        return real_score / total, fake_score / total

    # Fallback if a custom model uses unfamiliar class names
    values = list(raw_scores.values())
    if len(values) >= 2:
        return float(values[0]), float(values[1])
    return 0.5, 0.5


class DeepfakeClassifier:
    """Hugging Face ViT/CNN wrapper for Real vs. AI-Manipulated face classification."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = torch.device(device) if device else _pick_device()
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def predict(self, face_image: Image.Image | np.ndarray) -> ClassificationPrediction:
        """Run preprocessing + forward pass + softmax on a single face image."""
        pil_rgb = _to_pil_rgb(face_image)
        inputs = self.processor(images=pil_rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_tensor = outputs.logits[0].detach().cpu()
            probs_tensor = torch.softmax(logits_tensor, dim=-1)

        raw_scores: Dict[str, float] = {
            self.id2label.get(i, str(i)): float(probs_tensor[i].item())
            for i in range(len(probs_tensor))
        }
        real_score, fake_score = _map_scores_to_real_fake(raw_scores)

        is_fake = fake_score >= real_score
        label = "AI-Manipulated" if is_fake else "Real"
        confidence = fake_score if is_fake else real_score
        top_idx = int(torch.argmax(probs_tensor).item())

        return ClassificationPrediction(
            label=label,
            real_score=round(real_score, 4),
            fake_score=round(fake_score, 4),
            confidence=round(confidence, 4),
            raw_label=self.id2label.get(top_idx, str(top_idx)),
            raw_logits=[round(float(x), 4) for x in logits_tensor.tolist()],
            raw_scores={k: round(v, 4) for k, v in raw_scores.items()},
        )
