
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Intelligence",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path(__file__).parent / "osteoxai_best.keras"
CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60

# --------------------------------------------------
# THEME AND CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101313;
    --panel: #191e1e;
    --panel2: #202727;
    --green: #80b69a;
    --green2: #a4d3b5;
    --white: #e8eeee;
    --muted: #9ba8a4;
    --border: #343f3b;
}

.stApp {
    background:
      radial-gradient(ellipse at 80% 5%, #23352d 0%, transparent 35%),
      linear-gradient(135deg, #101313, #171c1c 65%, #101716);
    color: var(--white);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label, span {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    color: #e8eeee !important;
}

p {
    color: #b1bfba;
}

#MainMenu, footer {
    visibility: hidden;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #e8eeee;
}

.brand span {
    color: #83bb9b;
}

.eyebrow {
    color: #83bb9b;
    letter-spacing: 3px;
    font-size: 10px;
    font-weight: 800;
}

.hero {
    background: linear-gradient(115deg, #1d2925, #202726 65%, #18201e);
    border: 1px solid #3b5046;
    border-radius: 22px;
    padding: 42px;
    margin-top: 22px;
    margin-bottom: 35px;
    box-shadow: 0 15px 50px #00000035;
}

.hero h1 {
    font-size: clamp(35px, 5vw, 55px);
    line-height: 1.08;
    margin: 15px 0;
    font-weight: 800;
}

.hero h1 span {
    color: #8fc5a5;
}

.hero p {
    font-size: 15px;
    line-height: 1.8;
    max-width: 560px;
}

.panel {
    background: linear-gradient(145deg, #202727, #181e1d);
    border: 1px solid #38453f;
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 15px;
}

.section-title {
    font-size: 25px;
    font-weight: 800;
    margin: 35px 0 5px;
    color: #e6eeea;
}

.section-sub {
    color: #9ca9a3;
    font-size: 13px;
    margin-bottom: 22px;
}

.class-card {
    background: #1b2221;
    border: 1px solid #3a4740;
    border-radius: 15px;
    padding: 22px 17px;
    min-height: 175px;
}

.class-card h3 {
    font-size: 19px;
    margin: 12px 0 5px;
}

.class-card p {
    font-size: 12px;
    line-height: 1.6;
}

.normal { border-top: 3px solid #70b99a; }
.benign { border-top: 3px solid #c7a96d; }
.malignant { border-top: 3px solid #cb777e; }

.step-card {
    background: #1b2221;
    border: 1px solid #35433c;
    border-radius: 13px;
    padding: 18px;
    min-height: 145px;
}

.step-number {
    color: #83bd9d;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.step-icon {
    font-size: 27px;
    margin: 10px 0;
}

.step-card h4 {
    color: #e6eeea;
    font-size: 15px;
    margin: 5px 0;
}

.step-card p {
    font-size: 12px;
}

.result-box {
    background: linear-gradient(120deg, #21382d, #1b2925);
    border: 1px solid #638c73;
    border-radius: 16px;
    padding: 25px;
    margin: 20px 0;
}

.disclaimer {
    background: #202525;
    border-left: 3px solid #80b69a;
    padding: 17px;
    border-radius: 7px;
    color: #aab5b0;
    font-size: 12px;
    line-height: 1.7;
}

div.stButton > button {
    background: #80b69a;
    color: #101a14;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    min-height: 43px;
}

div.stButton > button:hover {
    background: #a4d3b5;
    color: #101a14;
}

[data-testid="stFileUploader"] {
    background: #1c2522;
    border: 1px dashed #719a81;
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #202927;
    border: 1px solid #3b5146;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #a4d3b5;
}

hr {
    border-color: #37413c;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div style="display:flex; justify-content:space-between;
align-items:center; flex-wrap:wrap; gap:12px;">
    <div>
        <div class="brand">🦴 OSTEO<span>XAI</span></div>
        <div class="eyebrow">BONE TUMOR CLASSIFICATION</div>
    </div>
    <div style="color:#a9b9b0;font-size:12px;">
        AI-POWERED IMAGING RESEARCH
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO SECTION WITH CUSTOM BONE ILLUSTRATION
# --------------------------------------------------

bone_svg = """
<svg viewBox="0 0 420 300" width="100%" xmlns="http://www.w3.org/2000/svg">
<defs>
 <linearGradient id="bone" x1="0" x2="1" y1="0" y2="1">
  <stop offset="0%" stop-color="#edf4ed"/>
  <stop offset="100%" stop-color="#8da99b"/>
 </linearGradient>
 <radialGradient id="glow">
  <stop offset="0%" stop-color="#5b9d79" stop-opacity=".4"/>
  <stop offset="100%" stop-color="#5b9d79" stop-opacity="0"/>
 </radialGradient>
</defs>
<ellipse cx="220" cy="150" rx="175" ry="135" fill="url(#glow)"/>
<g transform="rotate(-28 210 150)">
 <path d="M93 116 C58 78 25 111 49 147 C67 176 91 158 116 177
 L278 177 C305 158 328 177 347 147 C370 111 338 78 303 116
 C290 126 282 132 267 132 L128 132 C113 132 105 126 93 116Z"
 fill="url(#bone)" stroke="#c7d7cd" stroke-width="2"/>
 <path d="M125 145 L274 145" stroke="#718f80" stroke-width="3"
 stroke-dasharray="5 6" opacity=".7"/>
 <circle cx="212" cy="139" r="24" fill="#bb7d72" opacity=".85"/>
 <circle cx="212" cy="139" r="13" fill="#e5a39a" opacity=".9"/>
 <circle cx="212" cy="139" r="35" fill="none"
 stroke="#d18a80" stroke-width="2" stroke-dasharray="4 5"/>
</g>
<g fill="none" stroke="#83bd9d" opacity=".65">
 <circle cx="210" cy="150" r="58" stroke-dasharray="4 7"/>
 <path d="M250 112 L320 65 L370 65"/>
</g>
<text x="322" y="53" fill="#a4d3b5" font-size="11">BONE REGION</text>
<text x="323" y="82" fill="#d89a90" font-size="10">Illustrative lesion</text>
</svg>
"""

st.markdown(f"""
<div class="hero">
 <div style="display:grid;grid-template-columns:1.2fr 1fr;
 align-items:center;gap:20px;">
  <div>
   <div class="eyebrow">INTELLIGENT BONE IMAGING</div>
   <h1>See Beyond<br>the <span>Image.</span></h1>
   <p>
    An explainable deep learning research platform for
    three-class bone X-ray classification. Explore model
    predictions across Normal, Benign and Malignant categories
    with visual explanations.
   </p>
   <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:20px;">
    <span style="background:#294536;padding:7px 12px;border-radius:20px;
    color:#a9d6b9;font-size:11px;">EfficientNetB0</span>
    <span style="background:#294536;padding:7px 12px;border-radius:20px;
    color:#a9d6b9;font-size:11px;">Grad-CAM</span>
    <span style="background:#294536;padding:7px 12px;border-radius:20px;
    color:#a9d6b9;font-size:11px;">3 Classes</span>
   </div>
  </div>
  <div>{bone_svg}</div>
 </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CLASSIFICATION CATEGORIES
# --------------------------------------------------

st.markdown('<div class="section-title">Three-Class Classification</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="section-sub">
Explore the three categories recognized by the model.
</div>

<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
gap:15px;">

<div class="class-card normal">
 <div style="font-size:30px;">🦴</div>
 <h3>Normal</h3>
 <p>Healthy bone appearance without the classified lesion pattern.</p>
 <div class="eyebrow">CLASS 01</div>
</div>

<div class="class-card benign">
 <div style="font-size:30px;">🟡</div>
 <h3>Benign</h3>
 <p>Non-malignant bone lesion category.</p>
 <div class="eyebrow">CLASS 02</div>
</div>

<div class="class-card malignant">
 <div style="font-size:30px;">🔴</div>
 <h3>Malignant</h3>
 <p>Malignant bone lesion category.</p>
 <div class="eyebrow">CLASS 03</div>
</div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# WORKFLOW
# --------------------------------------------------

st.markdown('<div class="section-title">Analysis Workflow</div>',
            unsafe_allow_html=True)

st.markdown("""
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
gap:12px;margin-top:20px;">

<div class="step-card">
 <div class="step-number">01 / INPUT</div>
 <div class="step-icon">🩻</div>
 <h4>X-ray Upload</h4>
 <p>Upload a bone X-ray image.</p>
</div>

<div class="step-card">
 <div class="step-number">02 / PROCESS</div>
 <div class="step-icon">🧠</div>
 <h4>AI Analysis</h4>
 <p>EfficientNetB0 image processing.</p>
</div>

<div class="step-card">
 <div class="step-number">03 / EXPLAIN</div>
 <div class="step-icon">🔬</div>
 <h4>Grad-CAM</h4>
 <p>Visualize influential image regions.</p>
</div>

<div class="step-card">
 <div class="step-number">04 / OUTPUT</div>
 <div class="step-icon">📊</div>
 <h4>Classification</h4>
 <p>Explore three-class model scores.</p>
</div>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "osteoxai_best.keras was not found in the repository root."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prepare_image(image):
    image = image.convert("RGB")
    arr = np.asarray(image)
    tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
    tensor = tf.image.resize_with_pad(
        tensor, IMAGE_SIZE, IMAGE_SIZE
    )
    return tf.expand_dims(tensor, axis=0)


def find_backbone(model):
    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "efficientnet" in layer.name.lower()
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
                conv_outputs, x = feature_model(x, training=False)
            else:
                x = layer(x, training=False)

        class_score = x[:, class_index]

    if conv_outputs is None:
        raise ValueError("Could not access backbone feature maps.")

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("Gradients unavailable for Grad-CAM.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))

    feature_map = conv_outputs[0]

    heatmap = tf.reduce_sum(feature_map * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


def overlay_heatmap(image_tensor, heatmap):

    base = image_tensor[0].numpy()
    base = np.clip(base, 0, 255).astype(np.uint8)

    heatmap_img = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize(
        (base.shape[1], base.shape[0]),
        Image.Resampling.BILINEAR
    )

    colored = cm.get_cmap("jet")(
        np.asarray(heatmap_img) / 255.0
    )[..., :3]

    colored = np.uint8(255 * colored)

    overlay = np.uint8(
        np.clip(0.62 * base + 0.38 * colored, 0, 255)
    )

    return Image.fromarray(overlay)


# --------------------------------------------------
# ANALYSIS SECTION
# --------------------------------------------------

st.markdown('<div class="section-title">Analyze Your X-ray</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="section-sub">
Upload a JPEG or PNG bone X-ray to explore model predictions
and visual explanations.
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Choose a bone X-ray image",
    type=["jpg", "jpeg", "png"],
    key="xray_upload"
)

if uploaded is not None:

    try:

        original_image = Image.open(uploaded).convert("RGB")

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("#### Uploaded X-ray")
            st.image(original_image, use_container_width=True)

        with col2:
            st.markdown("#### Image information")
            st.metric("Image width", f"{original_image.width} px")
            st.metric("Image height", f"{original_image.height} px")
            st.metric("Input resolution", "224 × 224")

        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("RUN BONE IMAGE ANALYSIS", use_container_width=True):

            with st.spinner("Processing image with OsteoXAI..."):

                model = load_model()

                image_tensor = prepare_image(original_image)

                scores = model.predict(
                    image_tensor, verbose=0
                )[0]

                if len(scores) != 3:
                    raise ValueError(
                        "Expected three model outputs: Normal, Benign, Malignant."
                    )

                predicted_index = int(np.argmax(scores))
                predicted_class = CLASS_NAMES[predicted_index]
                max_score = float(scores[predicted_index])

                heatmap = make_gradcam(
                    model, image_tensor, predicted_index
                )

                gradcam_image = overlay_heatmap(
                    image_tensor, heatmap
                )

            # Prediction output

            st.markdown("---")
            st.markdown("### Analysis Results")

            st.markdown(f"""
            <div class="result-box">
                <div class="eyebrow">MODEL PREDICTION</div>
                <div style="font-size:34px;font-weight:800;
                color:#b5dfc2;margin:12px 0;">
                    {predicted_class}
                </div>
                <div style="color:#b6c4bc;font-size:13px;">
                    Highest model score: {max_score:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if max_score < LOW_SCORE_THRESHOLD:
                st.warning(
                    "Low model score. The classification requires "
                    "cautious interpretation. This threshold is provisional."
                )
            else:
                st.info(
                    "The displayed score is a model output, "
                    "not a clinically calibrated diagnostic probability."
                )

            # Visualization

            st.markdown("### Visual Explainability")

            img_col1, img_col2 = st.columns(2)

            with img_col1:
                st.markdown("#### Original X-ray")
                st.image(
                    original_image,
                    use_container_width=True
                )

            with img_col2:
                st.markdown("#### Grad-CAM Overlay")
                st.image(
                    gradcam_image,
                    use_container_width=True
                )

            st.caption(
                "Grad-CAM highlights image regions associated with "
                "the selected class score. It is not a segmentation "
                "or confirmed tumour boundary."
            )

            # Class scores

            st.markdown("### Class-wise Prediction Scores")

            for name, score in zip(CLASS_NAMES, scores):

                st.markdown(
                    f"**{name} — {float(score):.2%}**"
                )

                st.progress(
                    float(np.clip(score, 0, 1))
                )

            st.success("Image analysis completed.")

    except Exception as exc:
        st.error(f"Image analysis failed: {exc}")


# --------------------------------------------------
# ABOUT SECTION
# --------------------------------------------------

st.markdown("---")

st.markdown('<div class="section-title">About OsteoXAI</div>',
            unsafe_allow_html=True)

about1, about2 = st.columns(2)

with about1:
    st.markdown("""
    <div class="panel">
      <div class="eyebrow">MODEL ARCHITECTURE</div>
      <h3>EfficientNetB0</h3>
      <p>
      ImageNet-pretrained convolutional neural network,
      trained using transfer learning and fine-tuning
      for three-class bone X-ray image classification.
      </p>
      <div class="eyebrow">EXPLAINABILITY</div>
      <h3>Grad-CAM</h3>
      <p>
      Gradient-based visual explanation of image regions
      influencing the predicted class.
      </p>
    </div>
    """, unsafe_allow_html=True)

with about2:
    st.markdown("""
    <div class="panel">
      <div class="eyebrow">RESEARCH OBJECTIVE</div>
      <h3>Explainable Bone Imaging</h3>
      <p>
      Explore deep learning-based classification of
      Normal, Benign and Malignant bone X-ray images.
      </p>
      <div class="eyebrow">APPLICATION</div>
      <h3>Research Prototype</h3>
      <p>
      Designed for academic exploration of image
      classification and model explainability.
      </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.markdown("""
<div class="disclaimer">
<strong>Research Disclaimer:</strong> OsteoXAI is an academic
research prototype and is not a clinically validated medical device.
Its predictions and visual explanations must not be used for
diagnosis, screening, treatment decisions or other clinical purposes.
Always rely on qualified medical professionals for clinical assessment.
</div>

<div style="text-align:center;padding:28px 0 5px;
color:#82918a;font-size:11px;letter-spacing:1px;">
OSTEOXAI · EXPLAINABLE BONE TUMOR CLASSIFICATION
<br><br>
ACADEMIC RESEARCH PROJECT
</div>
""", unsafe_allow_html=True)
