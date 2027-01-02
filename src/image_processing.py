"""
Week 1 — Image Processing & Tensor Conversion Basics.

This module demonstrates the fundamental image operations needed before
feeding images into a deep learning model (CNN or Vision Transformer):
1. Loading an image from disk with OpenCV (BGR channel order).
2. Inspecting image dimensions (height, width, channels) and pixel values.
3. Converting between BGR (OpenCV default) and RGB (PyTorch/PIL/MediaPipe standard).
4. Resizing and cropping images.
5. Converting a NumPy image array (H, W, C) into a PyTorch tensor (C, H, W).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Load an image from disk in OpenCV's default BGR format."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise ValueError(f"OpenCV could not decode image file: {path}")
    return image_bgr


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an image from BGR (OpenCV) to RGB (standard display & ML order)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert an image from RGB back to BGR for OpenCV saving/display."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to (width, height) using bilinear interpolation."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Target dimensions must be positive, got ({width}, {height})")
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def center_crop(image: np.ndarray, crop_width: int, crop_height: int) -> np.ndarray:
    """Crop a region of size (crop_height, crop_width) from the center of an image."""
    height, width = image.shape[:2]
    crop_w = min(crop_width, width)
    crop_h = min(crop_height, height)

    start_x = (width - crop_w) // 2
    start_y = (height - crop_h) // 2
    return image[start_y : start_y + crop_h, start_x : start_x + crop_w]


def image_to_tensor(image_rgb: np.ndarray, add_batch_dim: bool = False) -> torch.Tensor:
    """
    Convert an RGB uint8 NumPy image (H, W, C) in [0, 255]
    to a float32 PyTorch tensor (C, H, W) normalized to [0.0, 1.0].

    If add_batch_dim=True, returns shape (1, C, H, W) ready for model inference.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}")

    # Move channel axis from last (H, W, C) to first (C, H, W) and scale to [0, 1]
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor


def save_processing_comparison(
    image_bgr: np.ndarray,
    image_rgb: np.ndarray,
    resized_rgb: np.ndarray,
    cropped_rgb: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a 2x2 visual summary of the image processing steps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    panels = [
        (image_bgr, "1. Loaded with OpenCV (BGR shown as RGB)"),
        (image_rgb, "2. Converted to RGB"),
        (resized_rgb, f"3. Resized ({resized_rgb.shape[1]}x{resized_rgb.shape[0]})"),
        (cropped_rgb, f"4. Center Cropped ({cropped_rgb.shape[1]}x{cropped_rgb.shape[0]})"),
    ]
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def inspect_image_pipeline(
    image_path: str | Path,
    resize_to: Tuple[int, int] = (224, 224),
    output_dir: str | Path | None = None,
) -> dict:
    """Run all Week 1 image operations and return metadata + tensor shapes."""
    image_bgr = load_image_bgr(image_path)
    height, width, channels = image_bgr.shape

    image_rgb = bgr_to_rgb(image_bgr)
    resized_rgb = resize_image(image_rgb, width=resize_to[0], height=resize_to[1])
    cropped_rgb = center_crop(image_rgb, crop_width=width // 2, crop_height=height // 2)

    tensor_chw = image_to_tensor(resized_rgb, add_batch_dim=False)
    tensor_bchw = image_to_tensor(resized_rgb, add_batch_dim=True)

    saved_plot = None
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_plot = save_processing_comparison(
            image_bgr=image_bgr,
            image_rgb=image_rgb,
            resized_rgb=resized_rgb,
            cropped_rgb=cropped_rgb,
            output_path=out_dir / "image_processing_steps.png",
        )

    return {
        "dimensions_hwc": (height, width, channels),
        "dtype": str(image_bgr.dtype),
        "pixel_min_max": (int(image_rgb.min()), int(image_rgb.max())),
        "tensor_chw_shape": tuple(tensor_chw.shape),
        "tensor_bchw_shape": tuple(tensor_bchw.shape),
        "tensor_min_max": (round(float(tensor_chw.min()), 4), round(float(tensor_chw.max()), 4)),
        "comparison_plot": str(saved_plot) if saved_plot else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1: Image Processing & Tensor Demo")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--out", default="samples/week1_outputs/image_demo", help="Output directory")
    parser.add_argument("--width", type=int, default=224, help="Target resize width")
    parser.add_argument("--height", type=int, default=224, help="Target resize height")
    args = parser.parse_args()

    summary = inspect_image_pipeline(
        image_path=args.image,
        resize_to=(args.width, args.height),
        output_dir=args.out,
    )
    print("=== Image Processing Summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
