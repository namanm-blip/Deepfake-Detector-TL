"""
Week 1 — Video Loading & Frame Extraction.

This module uses OpenCV (cv2.VideoCapture) to:
1. Open a video file and inspect FPS, total frame count, and resolution.
2. Sample frames either every N seconds (e.g., 1 frame/second) or every K frames.
3. Save extracted frames as JPEG images into a target output directory.
4. Generate a visual contact sheet of selected frames for quick inspection.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class VideoInfo:
    """Metadata describing an input video."""

    fps: float
    total_frames: int
    width: int
    height: int
    duration_seconds: float


@dataclass
class ExtractedFrame:
    """Represents a single frame sampled from a video."""

    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray
    saved_path: Path | None = None


def get_video_info(video_path: str | Path) -> VideoInfo:
    """Read basic video properties without decoding every frame."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (total_frames / fps) if fps > 0 else 0.0
        return VideoInfo(
            fps=fps,
            total_frames=total_frames,
            width=width,
            height=height,
            duration_seconds=duration,
        )
    finally:
        cap.release()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path | None = None,
    interval_seconds: float | None = 1.0,
    frame_step: int | None = None,
    max_frames: int | None = None,
) -> tuple[VideoInfo, List[ExtractedFrame]]:
    """
    Extract frames from a video at a time interval or fixed frame step.

    Args:
        video_path: Path to the input video.
        output_dir: Optional directory where extracted frames are saved as JPEGs.
        interval_seconds: Sample 1 frame every `interval_seconds` (used if frame_step is None).
        frame_step: Sample 1 frame every `frame_step` frames (overrides interval_seconds).
        max_frames: Optional cap on the total number of saved/returned frames.
    """
    info = get_video_info(video_path)
    if frame_step is not None:
        if frame_step <= 0:
            raise ValueError("frame_step must be a positive integer.")
        step = frame_step
    else:
        interval = interval_seconds if interval_seconds and interval_seconds > 0 else 1.0
        effective_fps = info.fps if info.fps > 0 else 30.0
        step = max(1, int(round(effective_fps * interval)))

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    extracted: List[ExtractedFrame] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                timestamp = (frame_idx / info.fps) if info.fps > 0 else 0.0
                saved_file = None
                if out_path is not None:
                    saved_file = out_path / f"frame_{frame_idx:05d}.jpg"
                    cv2.imwrite(str(saved_file), frame)

                extracted.append(
                    ExtractedFrame(
                        frame_index=frame_idx,
                        timestamp_sec=round(timestamp, 2),
                        image_bgr=frame,
                        saved_path=saved_file,
                    )
                )
                if max_frames is not None and len(extracted) >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    return info, extracted


def save_frame_grid(
    frames: List[ExtractedFrame],
    output_path: str | Path,
    max_display: int = 6,
) -> Path | None:
    """Save a contact-sheet visualization of selected extracted frames."""
    if not frames:
        return None

    selected = frames[:max_display]
    cols = min(3, len(selected))
    rows = (len(selected) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, item in zip(axes_list, selected):
        rgb = cv2.cvtColor(item.image_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(f"Frame {item.frame_index} ({item.timestamp_sec:.2f}s)", fontsize=9)
        ax.axis("off")

    for ax in axes_list[len(selected) :]:
        ax.axis("off")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1: Video Frame Extraction")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--out", default="samples/week1_outputs/frames", help="Directory for extracted frames")
    parser.add_argument("--interval-sec", type=float, default=1.0, help="Extract 1 frame every N seconds")
    parser.add_argument("--frame-step", type=int, default=None, help="Extract 1 frame every K frames")
    args = parser.parse_args()

    info, frames = extract_frames(
        video_path=args.video,
        output_dir=args.out,
        interval_seconds=args.interval_sec,
        frame_step=args.frame_step,
    )
    grid_path = save_frame_grid(frames, Path(args.out) / "selected_frames_grid.png")

    print("=== Video Metadata ===")
    print(f"  Resolution: {info.width}x{info.height}")
    print(f"  FPS: {info.fps:.2f}, Total frames: {info.total_frames}, Duration: {info.duration_seconds:.2f}s")
    print(f"  Extracted frames: {len(frames)} (saved to {args.out})")
    if grid_path:
        print(f"  Frame grid preview: {grid_path}")


if __name__ == "__main__":
    main()
