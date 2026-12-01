# 🧠 RadiaSense: Explainable Brain Tumor MRI Diagnostics (CNN + Grad-CAM)

An end-to-end deep learning medical imaging screening platform built with **TensorFlow/Keras**, **Grad-CAM**, and **Streamlit** to classify Brain MRI scans and generate real-time visual saliency heatmaps highlighting tumor activation regions.

🔴 **Live Interactive App:** [Launch RadiaSense on Streamlit Cloud](https://radiasense-diagnostic-imaging.streamlit.app/)

---

## 🚀 Key Results & Benchmarks
- **Validation Accuracy:** `97.33%` (20 epochs on Br35H Brain Tumor MRI dataset)
- **Validation Loss:** `0.1571`
- **Training Accuracy:** `100.00%` (`5.13e-04` loss)
- **Inference Latency:** `< 150ms` per scan on CPU (`tensorflow-cpu`)
- **Explainability:** Real-time Gradient-weighted Class Activation Mapping (**Grad-CAM**) extracted from the final `Conv2D` feature map

---

## 🧠 Model Architecture & Pipeline
RadiaSense processes raw MRI scans into interpretable clinical screening outputs through a 4-stage pipeline:

| Stage | Component | Configuration / Details |
| :--- | :--- | :--- |
| **1. Preprocessing** | Image Standardization | RGB conversion, `64×64` spatial resizing, and L2 axis normalization (`tf.keras.utils.normalize`) |
| **2. Feature Extraction** | 3-Block Custom CNN | `3 × [Conv2D(32, 3×3, He Uniform) → ReLU → MaxPooling2D(2×2)]` |
| **3. Classification Head** | Regularized Dense Layers | `Flatten → Dense(64, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)` |
| **4. Visual Explainability** | Pre-Sigmoid Grad-CAM | Computes spatial gradients against the final convolutional block (`COLORMAP_JET` overlay) to prevent sigmoid saturation |

---

## ✨ Key Dashboard Features
- **Dual Input Modes:** Test immediately using built-in sample MRI scans (`pred/`) or upload custom patient MRI scans (`.jpg`, `.jpeg`, `.png`).
- **Automated Confidence Scoring:** Displays color-coded diagnostic banners (`Tumor Detected` vs. `No Tumor Detected`) alongside a calibrated confidence progress meter.
- **Side-by-Side Grad-CAM Focus Map:** Overlays warm (**Red/Yellow**) attention heatmaps onto the `256×256` MRI scan so clinicians and reviewers can verify *where* the model focused.

---

## 📁 Repository Structure
```text
RadiaSense-Diagnostic-Imaging/
├── app.py                        # Interactive Streamlit web dashboard with Grad-CAM
├── mainTrain.py                  # CNN training & evaluation pipeline
├── brain_tumor_classifier.h5     # Trained Keras CNN model weights (97.33% Val Acc)
├── pred/                         # Sample test MRI scans for instant demoing
├── requirements.txt              # Lightweight CPU-optimized dependencies
└── README.md                     # Project documentation
