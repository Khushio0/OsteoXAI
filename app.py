
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OsteoXAI | Intelligent Bone Imaging",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "osteoxai_best.keras"

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #101a17, #151c1b, #101313);
    color: #e8eee9;
}

section[data-testid="stSidebar"] {
    background: #111b17;
    border-right: 1px solid #294438;
}

section[data-testid="stSidebar"] * {
    color: #dce9df;
}

.main-title {
    font-size: 43px;
    font-weight: 800;
    color: #d9eee0;
    letter-spacing: -1.5px;
}

.subtitle {
    color: #9aafa3;
    font-size: 15px;
}

.section-title {
    color: #c5e3d0;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
}

div[data-testid="stFileUploader"] {
    background: #1a2822;
    border: 1px dashed #527b62;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stMetric"] {
    background: #1b2923;
    border: 1px solid #355644;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #a8d7b6;
}

.stButton > button, .stDownloadButton > button {
    background: #315c43;
    color: white;
    border: 1px solid #537d60;
    border-radius: 9px;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: #467653;
    color: white;
    border-color: #8ab99a;
}

div[data-testid="stProgress"] > div > div {
    background-color: #72aa83;
}

hr {
    border-color: #34483d;
}

.footer {
    color: #83988b;
    text-align: center;
    font-size: 12px;
    padding: 20px;
}

.result-card {
    background: #1b2923;
    border: 1px solid #41664e;
    padding: 22px;
    border-radius: 15px;
    margin: 10px 0;
}

.result-label {
    color: #9eb9a7;
    font-size: 13px;
}

.result-value {
    color: #c8ebd2;
    font-size: 30px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Please add osteoxai_best.keras to the repository root."
        )
    return tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )


# ---------------- PREPROCESSING ----------------

def prepare_image(image):
    image = image.convert("RGB")
    arr = np.asarray(image)

    tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
    tensor = tf.image.resize_with_pad(
        tensor, IMAGE_SIZE, IMAGE_SIZE
    )

    return tf.expand_dims(tensor, axis=0)


# ---------------- GRAD-CAM ----------------

def find_backbone(model):
    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and (
            "efficientnet" in layer.name.lower()
            or "efficientnet" in layer.__class__.__name__.lower()
        )
    ]

    if not candidates:
        candidates = [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.Model)
        ]

    if not candidates:
        raise ValueError("EfficientNet backbone not found.")

    return candidates[0]


def make_gradcam(model, image_batch, class_index):

    backbone = find_backbone(model)

    conv_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if not conv_layers:
        raise ValueError("No convolutional layer found.")

    last_conv = conv_layers[-1]

    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[last_conv.output, backbone.output]
    )

    with tf.GradientTape() as tape:

        x = image_batch
        conv_outputs = None

        for layer in model.layers:

            if isinstance(layer, tf.keras.layers.InputLayer):
                continue

            if layer.name == backbone.name:
                conv_outputs, x = feature_model(
                    x, training=False
                )
            else:
                x = layer(x, training=False)

        predictions = x
        class_score = predictions[:, class_index]

    if conv_outputs is None:
        raise ValueError("Could not access Grad-CAM feature maps.")

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    feature_map = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_map * weights, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


def create_overlay(image_tensor, heatmap):

    base = image_tensor[0].numpy()
    base = np.clip(base, 0, 255).astype(np.uint8)

    heatmap_img = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize((224, 224))

    colored = cm.get_cmap("jet")(
        np.asarray(heatmap_img) / 255.0
    )[..., :3]

    colored = np.uint8(255 * colored)

    overlay = np.uint8(
        np.clip(
            0.62 * base + 0.38 * colored,
            0, 255
        )
    )

    return Image.fromarray(overlay)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🦴 OsteoXAI")

    st.caption("INTELLIGENT BONE IMAGING")

    st.markdown("---")

    st.markdown("### About the project")

    st.write(
        "An explainable deep learning research prototype "
        "for three-class bone X-ray image classification."
    )

    st.markdown("### Model information")

    st.write("**Architecture:** EfficientNetB0")
    st.write("**Learning:** Transfer Learning + Fine-Tuning")
    st.write("**Classification:** Three Classes")
    st.write("**Explainability:** Grad-CAM")

    st.markdown("---")

    st.caption("ACADEMIC RESEARCH PROJECT")


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">OsteoXAI <span style="color:#80b794;">.</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Explainable AI for Bone X-ray Image Classification</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.markdown(
    """
    <div style="background:#1b2923; padding:17px;
    border-radius:12px; border-left:4px solid #76a986;">
    <b style="color:#c7e5d0;">Imaging Intelligence Workspace</b>
    <p style="color:#a4b9aa; margin-bottom:0;">
    Upload a bone X-ray image to explore model predictions,
    class scores and visual explanations.
    </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("")

# ---------------- UPLOAD ----------------

st.markdown(
    '<div class="section-title">01 / Upload X-ray Image</div>',
    unsafe_allow_html=True
)

uploaded = st.file_uploader(
    "Select a bone X-ray image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)

if uploaded is None:

    st.markdown("")
    st.info(
        "Upload an X-ray image to begin the classification "
        "and explainability workflow."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Classification", "3 Classes")

    with col2:
        st.metric("Image Input", "224 × 224")

    with col3:
        st.metric("Explainability", "Grad-CAM")

else:

    try:

        original_image = Image.open(uploaded).convert("RGB")
        image_tensor = prepare_image(original_image)

        st.markdown(
            '<div class="section-title">02 / Image Analysis</div>',
            unsafe_allow_html=True
        )

        with st.spinner("Processing image through EfficientNetB0..."):

            model = load_model()

            scores = np.asarray(
                model.predict(image_tensor, verbose=0)[0]
            )

            if scores.shape != (3,) or not np.all(np.isfinite(scores)):
                raise ValueError("Unexpected model output. Expected three finite class scores.")

            predicted_index = int(np.argmax(scores))
            predicted_class = CLASS_NAMES[predicted_index]
            max_score = float(scores[predicted_index])

            heatmap = make_gradcam(
                model, image_tensor, predicted_index
            )

            overlay = create_overlay(
                image_tensor, heatmap
            )

        # IMAGE AND GRAD-CAM

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Original X-ray")

            st.image(
                original_image,
                use_container_width=True
            )

        with col2:

            st.markdown("#### Grad-CAM Visualization")

            st.image(
                overlay,
                use_container_width=True
            )

        st.caption(
            "Grad-CAM highlights image regions influencing "
            "the selected model prediction."
        )

        st.markdown("---")

        # PREDICTION

        st.markdown(
            '<div class="section-title">03 / Classification Result</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
            <div class="result-label">MODEL PREDICTED CLASS</div>
            <div class="result-value">{predicted_class}</div>
            <div class="result-label">
            Highest model score: {max_score:.1%}
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if max_score < LOW_SCORE_THRESHOLD:

            st.warning(
                "Low model score. The prediction may be uncertain. "
                "This threshold is provisional and not clinically validated."
            )

        # CLASS SCORES

        st.markdown(
            '<div class="section-title">04 / Class-wise Scores</div>',
            unsafe_allow_html=True
        )

        score_columns = st.columns(3)

        for i, name in enumerate(CLASS_NAMES):

            with score_columns[i]:

                st.metric(
                    name,
                    f"{float(scores[i]):.1%}"
                )

                st.progress(
                    float(np.clip(scores[i], 0, 1))
                )

        # IMAGE INFORMATION

        st.markdown("---")

        st.markdown(
            '<div class="section-title">05 / Image Information</div>',
            unsafe_allow_html=True
        )

        info1, info2, info3 = st.columns(3)

        info1.metric("Image Width", f"{original_image.width} px")
        info2.metric("Image Height", f"{original_image.height} px")
        info3.metric("Input Format", uploaded.type.split("/")[-1].upper())

        # DOWNLOADABLE SUMMARY

        st.markdown("---")

        st.markdown(
            '<div class="section-title">06 / Export Results</div>',
            unsafe_allow_html=True
        )

        report = f"""
OSTEOXAI
Explainable Bone X-ray Classification
-------------------------------------

Date: {datetime.now().strftime("%d-%m-%Y %H:%M")}

Predicted Class: {predicted_class}
Highest Model Score: {max_score:.2%}

CLASS-WISE MODEL SCORES
-----------------------
Normal: {scores[0]:.2%}
Benign: {scores[1]:.2%}
Malignant: {scores[2]:.2%}

MODEL INFORMATION
-----------------
Architecture: EfficientNetB0
Approach: Transfer Learning and Fine-Tuning
Input: 224 x 224
Explainability: Grad-CAM

DISCLAIMER
----------
This output is generated by an experimental research prototype.
It is intended strictly for academic and research purposes.
It is not a medical report or a clinical diagnosis.
"""

        st.download_button(
            label="↓ Download Prediction Summary",
            data=report,
            file_name="OsteoXAI_Results.txt",
            mime="text/plain",
            use_container_width=True
        )

    except Exception as exc:

        st.error(f"Image processing failed: {exc}")
        st.exception(exc)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
    <b style="color:#a9cbb3;">OSTEOXAI</b><br>
    Explainable AI • EfficientNetB0 • Grad-CAM<br><br>
    Developed strictly for academic and research purposes.
    Not intended for clinical diagnosis or medical decision-making.
    </div>
    """,
    unsafe_allow_html=True
)

       

    
           
