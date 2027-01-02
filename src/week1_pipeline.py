"""
Week 1 — End-to-End Pipeline:
Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images.

Also supports running face detection & cropping on standalone images so you can
test both single-image and video workflows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.face_detector import MediaPipeFaceDetector
from src.image_processing import inspect_image_pipeline, load_image_bgr
from src.video_processing import extract_frames, save_frame_grid


def save_face_crops_gallery(crop_paths: List[Path], output_path: Path, max_display: int = 8) -> Path | None:
    """Create a visual grid of cropped face images for quick inspection."""
    if not crop_paths:
        return None

    selected = crop_paths[:max_display]
    cols = min(4, len(selected))
    rows = (len(selected) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, crop_file in zip(axes_list, selected):
        bgr = cv2.imread(str(crop_file))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(crop_file.stem, fontsize=8)
        ax.axis("off")

    for ax in axes_list[len(selected) :]:
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_image_face_extraction(
    image_paths: List[str | Path],
    output_dir: str | Path,
    min_confidence: float = 0.7,
) -> dict:
    """Run Week 1 image inspection + MediaPipe face detection on one or more images."""
    out_root = Path(output_dir)
    annotated_dir = out_root / "annotated_images"
    crops_dir = out_root / "cropped_faces"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with MediaPipeFaceDetector(min_detection_confidence=min_confidence) as detector:
        for img_path in image_paths:
            path = Path(img_path)
            image_bgr = load_image_bgr(path)
            faces, annotated = detector.detect_and_crop(image_bgr)

            annotated_file = annotated_dir / f"{path.stem}_annotated.jpg"
            cv2.imwrite(str(annotated_file), annotated)

            crop_files = []
            for face in faces:
                crop_file = crops_dir / f"{path.stem}_face_{face.face_index}.jpg"
                cv2.imwrite(str(crop_file), face.crop_bgr)
                crop_files.append(str(crop_file))

            results.append(
                {
                    "image": str(path),
                    "faces_detected": len(faces),
                    "confidences": [f.confidence for f in faces],
                    "annotated_path": str(annotated_file),
                    "crop_paths": crop_files,
                }
            )

    return {"images_processed": len(results), "details": results}


def run_video_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    interval_seconds: float = 1.0,
    frame_step: int | None = None,
    min_confidence: float = 0.7,
) -> dict:
    """Run the complete Week 1 video-to-face-crops pipeline."""
    out_root = Path(output_dir)
    frames_dir = out_root / "extracted_frames"
    annotated_dir = out_root / "annotated_frames"
    crops_dir = out_root / "cropped_faces"

    annotated_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    info, frames = extract_frames(
        video_path=video_path,
        output_dir=frames_dir,
        interval_seconds=interval_seconds,
        frame_step=frame_step,
    )
    frame_grid = save_frame_grid(frames, out_root / "extracted_frames_grid.png")

    total_faces = 0
    frames_with_faces = 0
    frames_without_faces = 0
    saved_crops: List[Path] = []
    per_frame_log = []

    with MediaPipeFaceDetector(min_detection_confidence=min_confidence) as detector:
        for frame in frames:
            faces, annotated = detector.detect_and_crop(frame.image_bgr)
            annotated_file = annotated_dir / f"frame_{frame.frame_index:05d}_annotated.jpg"
            cv2.imwrite(str(annotated_file), annotated)

            if not faces:
                frames_without_faces += 1
                per_frame_log.append(
                    {
                        "frame_index": frame.frame_index,
                        "timestamp_sec": frame.timestamp_sec,
                        "faces_detected": 0,
                        "status": "no_face_detected",
                    }
                )
                continue

            frames_with_faces += 1
            frame_crop_paths = []
            for face in faces:
                crop_file = crops_dir / f"frame_{frame.frame_index:05d}_face_{face.face_index}.jpg"
                cv2.imwrite(str(crop_file), face.crop_bgr)
                saved_crops.append(crop_file)
                frame_crop_paths.append(str(crop_file))
                total_faces += 1

            per_frame_log.append(
                {
                    "frame_index": frame.frame_index,
                    "timestamp_sec": frame.timestamp_sec,
                    "faces_detected": len(faces),
                    "confidences": [f.confidence for f in faces],
                    "crops": frame_crop_paths,
                }
            )

    crops_gallery = save_face_crops_gallery(saved_crops, out_root / "cropped_faces_gallery.png")

    summary = {
        "video": str(video_path),
        "video_info": {
            "width": info.width,
            "height": info.height,
            "fps": round(info.fps, 2),
            "total_frames": info.total_frames,
            "duration_seconds": round(info.duration_seconds, 2),
        },
        "frames_extracted": len(frames),
        "frames_with_faces": frames_with_faces,
        "frames_without_faces": frames_without_faces,
        "total_faces_cropped": total_faces,
        "frame_grid": str(frame_grid) if frame_grid else None,
        "crops_gallery": str(crops_gallery) if crops_gallery else None,
        "per_frame": per_frame_log,
    }

    summary_file = out_root / "pipeline_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1: Face Extraction Pipeline")
    parser.add_argument("--video", help="Path to an input video")
    parser.add_argument("--images", nargs="+", help="One or more input image paths")
    parser.add_argument("--out", default="samples/week1_outputs", help="Output directory")
    parser.add_argument("--interval-sec", type=float, default=1.0, help="Seconds between sampled video frames")
    parser.add_argument("--frame-step", type=int, default=None, help="Fixed frame interval (overrides --interval-sec)")
    parser.add_argument("--min-confidence", type=float, default=0.7, help="Minimum MediaPipe face confidence")
    args = parser.parse_args()

    if not args.video and not args.images:
        parser.error("Provide at least --video or --images.")

    if args.images:
        first_img_stats = inspect_image_pipeline(
            image_path=args.images[0],
            output_dir=Path(args.out) / "image_processing_demo",
        )
        img_summary = run_image_face_extraction(
            image_paths=args.images,
            output_dir=Path(args.out) / "images",
            min_confidence=args.min_confidence,
        )
        print("=== Image Processing Stats (First Image) ===")
        print(json.dumps(first_img_stats, indent=2))
        print("=== Image Face Detection Summary ===")
        print(json.dumps(img_summary, indent=2))

    if args.video:
        vid_summary = run_video_pipeline(
            video_path=args.video,
            output_dir=Path(args.out) / "video",
            interval_seconds=args.interval_sec,
            frame_step=args.frame_step,
            min_confidence=args.min_confidence,
        )
        print("=== Video Pipeline Summary ===")
        print(json.dumps(vid_summary, indent=2))


if __name__ == "__main__":
    main()
