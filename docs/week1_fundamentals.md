# Week 1 Fundamentals — Beginner's Guide

This note summarizes the core computer vision and deep learning concepts behind Week 1 in plain language.

---

## 1. How Digital Images Are Represented (Pixels & Tensors)

- **Pixel:** A single dot in an image.
- **Grayscale image:** A 2D grid of brightness numbers from `0` (black) to `255` (white), stored as a NumPy array of shape `(Height, Width)`.
- **Color image (RGB / BGR):** Three stacked grids — one for **Red**, one for **Green**, and one for **Blue** — stored as shape `(Height, Width, 3)` with `uint8` values (`0–255`).
  - **OpenCV quirk:** `cv2.imread()` loads images in **BGR** order (Blue first), whereas **PyTorch, Pillow, Matplotlib, and MediaPipe** expect **RGB** order. Always convert with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` before displaying or feeding to a model.
- **PyTorch Tensor:** Deep learning models expect floating-point tensors in **Channels-First** order:
  - Single image: `(C, H, W)` — e.g. `(3, 224, 224)`
  - Batch of images: `(B, C, H, W)` — e.g. `(1, 3, 224, 224)`
  - Pixel values are usually scaled from `[0, 255]` to `[0.0, 1.0]` (`float32`), and often standardized using dataset mean/std in Week 2.

---

## 2. Basic Image Operations

- **Resizing:** Neural networks expect a fixed input resolution (for example `224 × 224`). Resizing scales the image grid to match that shape.
- **Cropping:** Selecting a rectangular slice of the NumPy array `img[y1:y2, x1:x2]`. In deepfake detection, cropping to just the **face** removes distracting background pixels so the classifier focuses only on facial features and artifacts.
- **Color Conversion:** Switching between BGR (OpenCV) and RGB (deep learning / visualization).

---

## 3. What Are CNNs (Convolutional Neural Networks)?

- A **CNN** scans small learnable filters (kernels, e.g., `3 × 3`) across an image.
- **Early layers** detect simple patterns like edges, skin gradients, and corners.
- **Middle layers** combine those into parts like eyes, noses, and mouth edges.
- **Deep layers** combine facial parts and subtle texture cues (such as unnatural blending boundaries or AI-generation artifacts) to classify the image as **Real** or **Fake**.

---

## 4. What Are Vision Transformers (ViTs)?

- A **Vision Transformer (ViT)** treats an image like a sequence of visual "words":
  1. It splits the image into fixed-size square **patches** (e.g., `16 × 16` pixels).
  2. Each patch is flattened into a vector (embedding) and tagged with its position.
  3. **Self-attention** layers let every patch compare itself with every other patch across the entire face.
- Because self-attention looks globally across the whole face at once, ViTs can spot inconsistencies between distant regions (e.g., mismatched lighting between left and right eyes, or subtle warping around the jawline).

---

## 5. Why Use Pre-Trained Models Instead of Training from Scratch?

- Training a CNN or ViT from scratch requires **hundreds of thousands of labeled images** and **expensive multi-GPU compute**.
- A **pre-trained model** has already learned rich visual features (edges, textures, faces) from massive datasets (like ImageNet or large deepfake benchmarks).
- With **transfer learning / pre-trained inference**, we can reuse that visual understanding directly in Week 2 (and fine-tune or compare models in Week 3) on a normal laptop or free Google Colab GPU.
