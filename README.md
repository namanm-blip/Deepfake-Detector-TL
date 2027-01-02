# Deepfake Detector — Independent Project

**Contributor:** Naman Meel  
**Enrollment Number:** 25113090  
**GitHub:** [@namanm-blip](https://github.com/namanm-blip)  
**Working Branch:** `feature/25113090-NamanMeel`

---

## 📖 Project Overview

With the rapid rise of AI-generated faces and deepfake videos, verifying the authenticity of visual media has become increasingly important. This project builds an end-to-end **Deepfake Detection System** capable of analyzing both **images** and **short videos**, automatically detecting and extracting faces, running inference with pre-trained deep learning models, and presenting confidence-scored predictions (**Real** vs. **AI-Manipulated**) through an interactive **Streamlit** web application.

---

## 🧠 Proposed Methodology & Pipeline

### 1. Image & Video Preprocessing + Face Extraction (Week 1)
- **Image Processing:** Load images using OpenCV, handle BGR-to-RGB color conversion, resize/crop images, and understand tensor representations (`C x H x W` / `B x C x H x W`) for deep learning inputs.
- **Video Frame Sampling:** Read video streams with OpenCV and sample frames at configurable intervals (e.g., 1 frame per second or fixed frame step) to avoid redundant computation.
- **Face Detection & Cropping:** Detect faces in images and sampled frames using **MediaPipe** (`FaceDetection` / `FaceLandmarker`), draw bounding boxes, crop face regions with clean margins, and gracefully handle edge cases (no face detected or multiple faces).

### 2. Pre-Trained Deepfake Classifier & Image MVP (Week 2)
- **Transfer Learning / Pre-trained Inference:** Load a suitable pre-trained Vision Transformer (ViT) or CNN deepfake detection model from the **Hugging Face Model Hub** using `transformers` and `torch` (e.g., `dima806/deepfake_vs_real_image_detection` or `prithivMLmods/Deep-Fake-Detector-v2-Model`, finalized after mentor review).
- **Inference Pipeline:** Convert cropped faces to the model's expected preprocessing format, compute raw logits, apply softmax probabilities for **Real** and **Fake** classes, and output both class labels and confidence scores.
- **Streamlit Image Web App (`app.py`):** Build an interactive UI allowing users to upload images, view detected face crops, inspect per-face predictions and confidence scores, and handle invalid inputs or zero-face images cleanly.

### 3. Video Analysis, Evaluation & Model Comparison (Week 3)
- **Video-Level Prediction & Aggregation:** Run frame sampling → face detection → per-frame classification across short videos and aggregate frame-level results into a video-level verdict using strategies such as **mean confidence averaging** and **majority voting**.
- **Model Evaluation:** Evaluate performance on a labeled subset of a public deepfake benchmark (such as **FaceForensics++** or **Celeb-DF**) using **Accuracy, Precision, Recall, F1-score, and Confusion Matrix**, ensuring no data leakage.
- **Model Comparison:** Compare predictions and failure modes across two pre-trained architectures to understand why models agree or disagree (e.g., compression artifacts, lighting, pose, or training distribution bias).

### 4. Polish, Documentation & Deployment (Week 4)
- Refine the Streamlit UI for both image and video workflows, finalize documentation, and deploy the demo (Hugging Face Spaces / Streamlit Cloud).

---

## 🛠️ Proposed Tech Stack

| Component | Tools / Libraries |
| :--- | :--- |
| Language | Python 3.10+ |
| Computer Vision & Video I/O | OpenCV (`opencv-python`), Pillow (`PIL`), NumPy |
| Face Detection | MediaPipe |
| Deep Learning & Inference | PyTorch, Hugging Face `transformers` |
| Web Application | Streamlit |
| Evaluation & Visualization | scikit-learn, Matplotlib / Seaborn |

---

## 📂 Current Project Structure

```text
Deepfake-Detector-TL/
├── README.md
├── Contributing.md
├── requirements.txt
├── docs/
│   └── week1_fundamentals.md         # Beginner guide: pixels, tensors, CNNs, ViTs & transfer learning
├── notebooks/
│   └── week1_foundations.ipynb       # Interactive Jupyter/Colab notebook for Week 1
├── src/
│   ├── __init__.py
│   ├── image_processing.py           # OpenCV loading, BGR->RGB, resize, crop, PyTorch tensor
│   ├── video_processing.py           # Video frame sampling (time interval or frame step) & grid view
│   ├── face_detector.py              # MediaPipe BlazeFace FaceDetector, bbox drawing & face cropping
│   └── week1_pipeline.py             # End-to-end Week 1 image & video face extraction CLI
└── samples/
    ├── inputs/                       # Public test images & generated test video
    └── week1_outputs/                # Sample Week 1 outputs, annotated frames & cropped faces
```

---

## 🚀 Setup & Running Week 1

1. Clone your fork and switch to your working branch:

```bash
git clone https://github.com/namanm-blip/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/25113090-NamanMeel
```

2. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Run the **Image Processing & Tensor Demo**:

```bash
python -m src.image_processing --image samples/inputs/sample_portrait.jpg --out samples/week1_outputs/image_demo
```

4. Run **Video Frame Extraction**:

```bash
python -m src.video_processing --video samples/inputs/sample_video.mp4 --interval-sec 1.0 --out samples/week1_outputs/frames_only
```

5. Run the **End-to-End Week 1 Pipeline** (Images + Video → Frames → Face Detection → Cropped Faces):

```bash
python -m src.week1_pipeline \
  --images samples/inputs/sample_portrait.jpg samples/inputs/no_face_sample.jpg \
  --video samples/inputs/sample_video.mp4 \
  --interval-sec 1.0 \
  --min-confidence 0.7 \
  --out samples/week1_outputs
```

> **Note:** On first run, `src/face_detector.py` automatically downloads Google MediaPipe's official `blaze_face_short_range.tflite` model into `models/`.

---

## 🧪 Week 1 Sample Outputs & Observations

- **Image Processing:** Confirmed BGR-to-RGB conversion, resizing to `224 × 224`, center cropping, and PyTorch tensor conversion from `(H, W, 3)` `uint8` (`[0, 255]`) to `(1, 3, 224, 224)` `float32` (`[0.0, 1.0]`).
- **Face Detection & Thresholding:** Using `min_confidence=0.7`, MediaPipe accurately detected the face in `sample_portrait.jpg` (`92.19%` confidence) and rejected `no_face_sample.jpg` (`0` faces). During testing, setting `min_confidence=0.5` produced a false positive (`64.16%`) on the standalone apple image, highlighting why confidence thresholds must be tuned carefully.
- **Video Pipeline (`sample_video.mp4`, 4.0s @ 10 FPS):** Sampled `4` frames at 1-second intervals (`0.0s`, `1.0s`, `2.0s`, `3.0s`), detected & cropped `3` faces (`92.05%–92.64%`), and handled the face-free frame at `2.0s` cleanly without crashing.

| Image Processing Steps | Extracted Video Frames | Cropped Faces Gallery |
| :---: | :---: | :---: |
| ![Image Processing](samples/week1_outputs/image_processing_demo/image_processing_steps.png) | ![Extracted Frames](samples/week1_outputs/video/extracted_frames_grid.png) | ![Cropped Faces](samples/week1_outputs/video/cropped_faces_gallery.png) |

---

## 📅 Progress Tracker

- [x] **Step 0:** Fork repository, set up branch `feature/25113090-NamanMeel`, and submit initial `README.md` PR ([#119](https://github.com/priyanshi-717/Deepfake-Detector-TL/pull/119))
- [x] **Week 1:** Foundations, image/video processing & MediaPipe face extraction pipeline
- [ ] **Week 2:** Pre-trained Hugging Face deepfake classifier & Streamlit image detection MVP
- [ ] **Week 3:** Video deepfake detection, score aggregation, benchmark evaluation & model comparison
- [ ] **Week 4:** UI polish, deployment & demo
