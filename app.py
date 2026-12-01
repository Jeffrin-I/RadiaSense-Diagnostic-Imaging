import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image

# Page setup
st.set_page_config(
    page_title="RadiaSense | Brain MRI Screening Assistant",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_cnn():
    model = tf.keras.models.load_model("brain_tumor_classifier.h5")
    _ = model(tf.zeros((1, 64, 64, 3)))
    return model

def generate_gradcam(img_norm, model):
    last_conv_idx = max(i for i, l in enumerate(model.layers) if isinstance(l, tf.keras.layers.Conv2D))
    x = tf.convert_to_tensor(img_norm, dtype=tf.float32)
    with tf.GradientTape() as tape:
        for i, layer in enumerate(model.layers[:-1]):  # Stop right before final sigmoid activation
            x = layer(x, training=False)
            if i == last_conv_idx:
                conv_out = x
                tape.watch(conv_out)
        score = tf.abs(x[:, 0])
    grads = tape.gradient(score, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

model = load_cnn()

# --- HEADER ---
st.title("🧠 RadiaSense: AI Brain MRI Screening Assistant")
st.markdown(
    "Upload a Brain MRI scan—or pick a sample scan—to check for signs of a brain tumor "
    "and see **exactly which area of the scan** the AI focused on."
)
st.divider()

# --- MAIN LAYOUT ---
left_col, right_col = st.columns([1, 2], gap="large")

with left_col:
    st.subheader("Step 1: Choose a Brain MRI Scan")
    sample_files = (
        sorted([f for f in os.listdir("pred") if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if os.path.exists("pred")
        else []
    )

    if sample_files:
        source = st.radio(
            "How would you like to test the AI?",
            ["Try a built-in sample MRI", "Upload my own MRI image"],
        )
    else:
        source = "Upload my own MRI image"

    pil_img = None
    if source == "Try a built-in sample MRI":
        chosen = st.selectbox("Pick a sample scan:", sample_files)
        pil_img = Image.open(os.path.join("pred", chosen)).convert("RGB")
        st.caption(f"Loaded sample file: `{chosen}`")
    else:
        uploaded = st.file_uploader(
            "Upload a Brain MRI image (JPG or PNG)",
            type=["jpg", "jpeg", "png"],
            help="Standard axial/coronal brain MRI images work best."
        )
        if uploaded:
            pil_img = Image.open(uploaded).convert("RGB")

    with st.expander("ℹ️ How does this AI work?"):
        st.write(
            "- **Step 1 (Scan Analysis):** A Convolutional Neural Network (CNN) trained with **97.33% accuracy** scans the MRI patterns.\n"
            "- **Step 2 (AI Heatmap):** Using **Grad-CAM**, the app highlights the exact tissue regions that influenced the AI's decision."
        )

with right_col:
    st.subheader("Step 2: AI Screening Result & Visual Explanation")

    if pil_img is not None:
        # Preprocess image (matches mainTrain.py)
        resized = pil_img.resize((64, 64))
        arr = np.array(resized, dtype=np.float32)
        norm_input = tf.keras.utils.normalize(np.expand_dims(arr, axis=0), axis=1)

        # Predict
        prob_tumor = float(model.predict(norm_input, verbose=0)[0][0])
        is_tumor = prob_tumor >= 0.5
        confidence = prob_tumor * 100 if is_tumor else (1.0 - prob_tumor) * 100

        # Result Banner
        if is_tumor:
            st.error(f"### ⚠️ Possible Tumor Detected ({confidence:.1f}% Confidence)")
            st.write(
                "The AI detected abnormal tissue patterns consistent with a brain tumor. "
                "Check the **red/yellow highlighted zone** in the heatmap below to see where the AI focused."
            )
        else:
            st.success(f"### ✅ No Tumor Detected ({confidence:.1f}% Confidence)")
            st.write(
                "The AI did not detect tumor-like abnormalities in this MRI scan. "
                "The brain tissue patterns appear normal."
            )

        # Confidence Meter
        st.write("**AI Confidence Score:**")
        st.progress(min(max(confidence / 100.0, 0.0), 1.0))

        # Generate Grad-CAM Overlay
        heatmap = generate_gradcam(norm_input, model)
        heatmap_resized = cv2.resize(heatmap, (256, 256))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        orig_256 = cv2.cvtColor(np.array(pil_img.resize((256, 256))), cv2.COLOR_RGB2BGR)
        overlay = cv2.cvtColor(cv2.addWeighted(orig_256, 0.6, heatmap_color, 0.4, 0), cv2.COLOR_BGR2RGB)

        # Side-by-Side Comparison
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(pil_img.resize((256, 256)), caption="1. Original Brain MRI Scan", use_container_width=True)
        with img_col2:
            st.image(overlay, caption="2. AI Focus Map (Red/Yellow = High Attention)", use_container_width=True)

        st.info(
            "💡 **How to read the AI Focus Map:** Warm colors (**Red / Yellow**) show the exact pixels the AI used most "
            "to make its decision, while cool colors (**Blue**) were ignored."
        )
    else:
        st.info("👈 Upload a Brain MRI image on the left to view the screening result and AI focus map.")

# --- FOOTER DISCLAIMER ---
st.divider()
st.caption(
    "⚕️ **Medical Disclaimer:** RadiaSense is an educational AI portfolio project built for research and demonstration purposes only. "
    "It is not a certified medical device and should not be used for clinical diagnosis."
)