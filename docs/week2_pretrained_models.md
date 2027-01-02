# Week 2 Guide — Pre-Trained Models, Inference & Softmax

This guide explains how pre-trained Hugging Face models work in Week 2 in plain language.

---

## 1. What Are Pre-Trained Models & Transfer Learning?

- Imagine teaching someone to spot forged paintings. You don't start by teaching them what a line, color, or face is — they already know how eyes see the world.
- A **pre-trained model** is a neural network that has already been trained on millions of images (like ImageNet) and then **fine-tuned** on real vs. fake/deepfake datasets.
- **Transfer learning** means taking that already-trained model and reusing its learned weights so we get strong predictions immediately without needing days of GPU training.

---

## 2. What Is Hugging Face & the Model Hub?

- **Hugging Face** is like "GitHub for AI models". Developers and researchers upload:
  1. Model weights (`.safetensors` / `.bin`)
  2. Architecture config (`config.json`, including `id2label` such as `{0: "Realism", 1: "Deepfake"}` or `{0: "Real", 1: "Fake"}`)
  3. Preprocessing config (`preprocessor_config.json` — exact resize size and color normalization the model expects!)
  4. A **Model Card (`README.md`)** explaining what dataset the model was trained on, its limitations, and intended use.

---

## 3. What Happens During Inference?

When we pass a cropped face image into the model (`torch.no_grad()` + `model.eval()`):

1. **Preprocessing (`AutoImageProcessor`):** Resizes the cropped RGB face (e.g., to `224 × 224`), converts to a tensor `(1, 3, 224, 224)`, and normalizes RGB channels with the exact mean/std used during training.
2. **Forward Pass → Logits:** The model outputs raw unnormalized numbers, one per class — for example `logits = [-1.42, 2.35]`. Logits can be negative or greater than 1; they are NOT percentages yet.
3. **Softmax → Probabilities (Confidence Scores):** Softmax converts logits into probabilities that are between `0` and `1` and sum to `1.0` (`100%`):
   $$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
   In the example above, `softmax([-1.42, 2.35])` ≈ `[0.0225, 0.9775]` → **2.25% Real, 97.75% Fake**.
4. **Label Mapping (`config.id2label`):** We map the index with the highest score (`argmax`) using the model's `id2label` dictionary so we always label Real vs. AI-Manipulated accurately without hardcoding class indices blindly!
