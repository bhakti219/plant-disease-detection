"""
app.py — Plant Disease Detection  •  Streamlit Web App

Run with:
    streamlit run app.py
"""

import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import plotly.graph_objects as go

from gradcam import generate_gradcam_overlay

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1a0f; color: #e8f5e9; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a2e1a;
        border-right: 1px solid #2e4a2e;
    }

    /* Cards */
    .result-card {
        background: linear-gradient(135deg, #1b3a1b, #0f2a0f);
        border: 1px solid #3a7a3a;
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
    }
    .metric-box {
        background: #0d200d;
        border: 1px solid #2a5a2a;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .disease-name {
        font-size: 2rem;
        font-weight: 700;
        color: #66bb6a;
    }
    .confidence-text {
        font-size: 1.1rem;
        color: #a5d6a7;
    }
    .healthy-badge {
        background: #1b5e20;
        color: #a5d6a7;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .disease-badge {
        background: #7f1d1d;
        color: #fca5a5;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    /* Upload zone */
    [data-testid="stFileUploader"] {
        border: 2px dashed #3a7a3a !important;
        border-radius: 12px !important;
        background: #0d200d !important;
    }
    h1, h2, h3 { color: #81c784; }
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover { background: #43a047; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD MODEL  (cached so it loads only once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_model_and_classes():
    model_path = "models/plant_disease_model.h5"
    classes_path = "models/class_names.json"

    if not os.path.exists(model_path):
        return None, None

    model = tf.keras.models.load_model(model_path)

    with open(classes_path) as f:
        class_names = json.load(f)

    return model, class_names


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def predict(model, pil_image, class_names, img_size=(224, 224)):
    """Return (predicted_label, confidence, all_probabilities)."""
    resized = pil_image.resize(img_size).convert("RGB")
    img_array = np.expand_dims(np.array(resized) / 255.0, axis=0)
    probs = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


# ─────────────────────────────────────────────
# TOP-K PROBABILITY CHART
# ─────────────────────────────────────────────
def plot_top_k(class_names, probs, k=5):
    top_idx = np.argsort(probs)[::-1][:k]
    labels = [class_names[i].replace("_", " ").title() for i in top_idx]
    values = [float(probs[i]) * 100 for i in top_idx]
    colors = ["#66bb6a" if "healthy" in labels[0].lower() else "#ef9a9a"]
    colors += ["#a5d6a7"] * (k - 1)

    fig = go.Figure(go.Bar(
        x=values, y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8f5e9"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False),
        margin=dict(l=0, r=60, t=10, b=10),
        height=250,
    )
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Plant Doctor")
    st.markdown("---")
    st.markdown("**How to use**")
    st.markdown("""
1. Upload a leaf photo  
2. Click **Analyse**  
3. See diagnosis + heatmap  
4. Read treatment tips  
    """)
    st.markdown("---")
    st.markdown("**About Grad-CAM**")
    st.markdown(
        "The heatmap shows *where* the AI looked — "
        "red/yellow = high attention, blue = low attention."
    )
    st.markdown("---")

    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)
    top_k = st.slider("Top-K classes to show", 3, 10, 5)

    st.markdown("---")
    st.caption("Built with TensorFlow · MobileNetV2 · Streamlit")


# ─────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────
st.markdown("# 🌿 Plant Disease Detector")
st.markdown("Upload a leaf image and the AI will diagnose any diseases present.")
st.markdown("---")

model, class_names = load_model_and_classes()

if model is None:
    st.warning(
        "⚠️  No trained model found.\n\n"
        "Please run `python train.py` first, then restart the app."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Drop a leaf image here",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, PNG, WebP",
)

if uploaded_file:
    pil_image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 📷 Uploaded Image")
        st.image(pil_image, use_container_width=True)

    with col2:
        st.markdown("### 🔬 Diagnosis")

        with st.spinner("Analysing …"):
            label, confidence, probs = predict(model, pil_image, class_names)
            is_healthy = "healthy" in label.lower()

        badge = (
            '<span class="healthy-badge">✅ Healthy</span>'
            if is_healthy
            else '<span class="disease-badge">⚠️ Disease Detected</span>'
        )

        st.markdown(
            f"""
            <div class="result-card">
                {badge}
                <p class="disease-name">{label.replace("_", " ").title()}</p>
                <p class="confidence-text">Confidence: <strong>{confidence*100:.1f}%</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"#### Top-{top_k} Predictions")
        st.plotly_chart(
            plot_top_k(class_names, probs, k=top_k),
            use_container_width=True,
        )

    # ── Grad-CAM section ──
    if show_gradcam:
        st.markdown("---")
        st.markdown("### 🔥 Grad-CAM Heatmap — What the AI Focused On")

        with st.spinner("Generating Grad-CAM …"):
            overlay, heatmap, _ = generate_gradcam_overlay(model, pil_image)

        g1, g2, g3 = st.columns([1, 1, 1], gap="medium")
        with g1:
            st.markdown("**Original**")
            st.image(pil_image, use_container_width=True)
        with g2:
            st.markdown("**Grad-CAM Overlay**")
            st.image(overlay, use_container_width=True)
        with g3:
            st.markdown("**Heatmap Only**")
            # Render grayscale heatmap as green-tinted image
            import cv2, numpy as np
            hm8 = np.uint8(255 * heatmap)
            hm_resized = cv2.resize(hm8, (pil_image.width, pil_image.height))
            colored = cv2.applyColorMap(hm_resized, cv2.COLORMAP_VIRIDIS)
            colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            st.image(Image.fromarray(colored_rgb), use_container_width=True)

        st.info(
            "🔴 Red/Yellow = regions the model weighted heavily  •  "
            "🔵 Blue = low-importance regions"
        )

    # ── Treatment tips ──
    st.markdown("---")
    st.markdown("### 💊 General Treatment Tips")
    if is_healthy:
        st.success(
            "Your plant looks healthy! Maintain regular watering, adequate sunlight, "
            "and periodic fertilisation to keep it thriving."
        )
    else:
        st.error(
            f"**{label.replace('_', ' ').title()}** detected. "
            "General recommendations:\n\n"
            "- Remove and destroy infected leaves immediately.\n"
            "- Apply appropriate fungicide/pesticide (consult an agronomist).\n"
            "- Improve air circulation around plants.\n"
            "- Avoid overhead watering to reduce leaf wetness.\n"
            "- Rotate crops in subsequent seasons.\n\n"
            "_Always consult a certified agronomist for treatment decisions._"
        )
