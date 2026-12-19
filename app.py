
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Classification",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
MODEL_PATH = ROOT / "osteoxai_best.keras"

CLASSES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60

IMAGE_FILES = {
    "Normal": ASSETS / "normal_bone.jpg",
    "Benign": ASSETS / "benign_tumor.jpg",
    "Malignant": ASSETS / "malignant_tumor.jpg"
}


# =====================================================
# DARK GRAPHITE + EMERALD DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;600;700;800&display=swap');

.stApp {
    background:
      radial-gradient(ellipse at 90% 0%, #1b302a 0%, transparent 32%),
      linear-gradient(140deg, #101413, #171b1d 55%, #101514);
    color: #e5e9e7;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1320px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #e9eeeb !important;
    font-family: 'Manrope', sans-serif !important;
}

p {
    color: #aeb9b4;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    color: #e6ece8;
    letter-spacing: 1px;
}

.brand span {
    color: #72bd98;
}

.brand-sub {
    color: #82938a;
    font-size: 9px;
    letter-spacing: 3px;
    font-weight: 700;
}

.eyebrow {
    color: #81c4a0;
    font-size: 10px;
    letter-spacing: 2.5px;
    font-weight: 800;
}

.hero {
    background:
      radial-gradient(ellipse at 75% 50%, #284b3a 0%, transparent 40%),
      linear-gradient(110deg, #202628, #121817 75%);
    border: 1px solid #40534a;
    border-radius: 22px;
    padding: 36px;
    min-height: 300px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.hero h1 {
    font-size: clamp(38px, 5vw, 59px);
    line-height: 1.08;
    letter-spacing: -2px;
    margin: 14px 0;
}

.hero h1 span {
    color: #83c7a2;
}

.hero p {
    font-size: 14px;
    line-height: 1.9;
    max-width: 550px;
}

.hero-image {
    height: 300px;
    border: 1px solid #40534a;
    border-radius: 22px;
    overflow: hidden;
    background: #171e20;
}

.hero-image img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    filter: grayscale(65%) brightness(.8);
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #e4ebe6;
    margin-top: 34px;
    margin-bottom: 5px;
}

.section-caption {
    font-size: 12px;
    color: #91a199;
    margin-bottom: 18px;
}

.workflow {
    background: linear-gradient(145deg, #242b2c, #171e1d);
    border: 1px solid #394b43;
    border-radius: 14px;
    padding: 19px;
    min-height: 150px;
}

.workflow-icon {
    font-size: 26px;
    margin-bottom: 10px;
}

.step {
    font-size: 10px;
    color: #83c59e;
    letter-spacing: 1.5px;
    font-weight: 800;
}

.step-title {
    color: #e3ebe5;
    font-weight: 700;
    margin-top: 9px;
    font-size: 14px;
}

.step-desc {
    color: #9caaa2;
    font-size: 11px;
    margin-top: 5px;
    line-height: 1.5;
}

.class-card {
    background: #202729;
    border: 1px solid #43504c;
    border-radius: 15px;
    padding: 12px;
    overflow: hidden;
}

.class-card.normal {
    border-color: #5c9d7a;
}

.class-card.benign {
    border-color: #b39a62;
}

.class-card.malignant {
    border-color: #a95d66;
}

.class-title {
    font-size: 19px;
    font-weight: 800;
    color: #e8eee9;
    padding: 9px 5px 0;
}

.class-desc {
    color: #a5b1aa;
    font-size: 11px;
    padding: 3px 5px 8px;
}

.class-tag {
    font-size: 9px;
    letter-spacing: 1px;
    font-weight: 800;
    padding: 5px 9px;
    border-radius: 20px;
    display: inline-block;
    margin: 5px;
}

.normal-tag {
    background: #203e30;
    color: #a2d8b4;
}

.benign-tag {
    background: #403622;
    color: #e4c98a;
}

.malignant-tag {
    background: #43272b;
    color: #f0a0a8;
}

.upload-box {
    background: #202729;
    border: 1px solid #526c5d;
    border-radius: 18px;
    padding: 20px;
}

.result-box {
    background: linear-gradient(135deg, #263b31, #1b2525);
    border: 1px solid #639476;
    border-radius: 16px;
    padding: 23px;
}

.result-heading {
    color: #9dc9ad;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-class {
    font-size: 35px;
    font-weight: 800;
    color: #b1ddbe;
    margin-top: 8px;
}

.score-track {
    height: 9px;
    border-radius: 20px;
    background: #343e3b;
    overflow: hidden;
    margin: 8px 0 18px;
}

.score-fill {
    height: 100%;
    border-radius: 20px;
    background: linear-gradient(90deg, #4d906e, #9bd4ac);
}

div[data-testid="stFileUploader"] {
    background: #202729;
    border: 1px dashed #6b9278;
    border-radius: 14px;
    padding: 14px;
}

div[data-testid="stImage"] img {
    border-radius: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background: #315e48;
    border: 1px solid #6b9b7b;
    color: white;
    border-radius: 9px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #467b5d;
    color: white;
}

div[data-testid="stMetric"] {
    background: #202729;
    border: 1px solid #405049;
    padding: 13px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #9ed0ad;
}

.footer {
    text-align: center;
    font-size: 11px;
    color: #82938a;
    line-height: 2;
    padding: 22px 0;
}

hr {
    border-color: #35433e;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file osteoxai_best.keras was not found."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# =====================================================
# PREPROCESSING
# =====================================================

def prepare_image(image):

    image = image.convert("RGB")

    tensor = tf.convert_to_tensor(
        np.asarray(image),
        dtype=tf.float32
    )

    tensor = tf.image.resize_with_pad(
        tensor, IMAGE_SIZE, IMAGE_SIZE
    )

    # Preserve the original 0-255 training input range.
    return tf.expand_dims(tensor, axis=0)


# =====================================================
# GRAD-CAM
# =====================================================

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
        raise ValueError("Convolutional layer not found.")

    last_conv = conv_layers[-1]

    feature_model = tf.keras.Model(
        backbone.input,
        [last_conv.output, backbone.output]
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

        class_score = x[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap /= (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


def create_overlay(image_tensor, heatmap):

    base = np.clip(
        image_tensor[0].numpy(), 0, 255
    ).astype(np.uint8)

    heatmap_image = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    colored = cm.get_cmap("jet")(
        np.asarray(heatmap_image) / 255
    )[..., :3]

    colored = np.uint8(255 * colored)

    result = np.uint8(
        np.clip(
            .62 * base + .38 * colored,
            0, 255
        )
    )

    return Image.fromarray(result)


# =====================================================
# REUSABLE IMAGE HELPER
# =====================================================

def show_asset(path, caption=None):

    if path.exists():
        st.image(
            str(path),
            use_container_width=True
        )
    else:
        st.markdown(
            """
            <div style="
                background:#202729;
                border:1px dashed #50645a;
                border-radius:12px;
                padding:35px;
                text-align:center;
                color:#a1b2a7;">
                🩻<br><br>
                <b>Bone imaging visual</b><br>
                <small>Add the image to the assets folder.</small>
            </div>
            """,
            unsafe_allow_html=True
        )

    if caption:
        st.caption(caption)


# =====================================================
# HEADER
# =====================================================

left, right = st.columns([2, 2])

with left:
    st.markdown("""
    <div class="brand">🦴 OSTEO<span>XAI</span></div>
    <div class="brand-sub">BONE TUMOR CLASSIFICATION</div>
    """, unsafe_allow_html=True)

with right:
    page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed"
    )


# =====================================================
# HOME
# =====================================================

if page == "Home":

    hero_left, hero_right = st.columns([1.1, 1])

    with hero_left:

        st.markdown("""
        <div class="hero">
            <div class="eyebrow">
                AI-POWERED BONE IMAGING RESEARCH
            </div>

            <h1>
                Osteo<span>XAI</span>
            </h1>

            <h3 style="font-size:21px;">
                Explainable Bone Tumor Classification
            </h3>

            <p>
                Explore three-class bone X-ray classification
                using deep learning. Distinguish between
                Normal, Benign and Malignant image categories
                with visual explanations.
            </p>

            <div style="margin-top:12px;">
                <span class="class-tag normal-tag">EFFICIENTNETB0</span>
                <span class="class-tag normal-tag">GRAD-CAM</span>
                <span class="class-tag normal-tag">RESEARCH PROTOTYPE</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with hero_right:

        if HERO_IMAGE := ASSETS / "hero_xray.jpg":
            if HERO_IMAGE.exists():
                st.markdown(
                    '<div class="hero-image">',
                    unsafe_allow_html=True
                )
                st.image(
                    str(HERO_IMAGE),
                    use_container_width=True
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="hero-image" style="
                    display:flex;
                    justify-content:center;
                    align-items:center;
                    background:radial-gradient(circle,#33463d,#151b1c 70%);
                    text-align:center;">
                    <div>
                        <div style="font-size:100px;">🩻</div>
                        <div style="color:#9ec9aa;letter-spacing:2px;">
                            BONE IMAGING INTELLIGENCE
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # WORKFLOW

    st.markdown(
        '<div class="section-title">How OsteoXAI Works</div>'
        '<div class="section-caption">'
        'From X-ray input to explainable model output.'
        '</div>',
        unsafe_allow_html=True
    )

    steps = [
        ("01", "🩻", "Upload", "Add a bone X-ray image."),
        ("02", "🧠", "Analyze", "EfficientNetB0 processing."),
        ("03", "🔬", "Visualize", "Generate Grad-CAM heatmaps."),
        ("04", "📊", "Classify", "Explore three model classes.")
    ]

    cols = st.columns(4)

    for col, step in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class="workflow">
                <div class="step">STEP {step[0]}</div>
                <div class="workflow-icon">{step[1]}</div>
                <div class="step-title">{step[2]}</div>
                <div class="step-desc">{step[3]}</div>
            </div>
            """, unsafe_allow_html=True)

    # CLASSIFICATION

    st.markdown(
        '<div class="section-title">Three-Class Classification</div>'
        '<div class="section-caption">'
        'The model predicts one of three bone X-ray image categories.'
        '</div>',
        unsafe_allow_html=True
    )

    cols = st.columns(3)

    descriptions = {
        "Normal": (
            "normal",
            "normal-tag",
            "Healthy bone appearance"
        ),
        "Benign": (
            "benign",
            "benign-tag",
            "Non-malignant bone lesion"
        ),
        "Malignant": (
            "malignant",
            "malignant-tag",
            "Malignant bone lesion"
        )
    }

    for col, name in zip(cols, CLASSES):

        style, tag, description = descriptions[name]

        with col:

            st.markdown(
                f'<div class="class-card {style}">',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<span class="class-tag {tag}">'
                f'{name.upper()}</span>',
                unsafe_allow_html=True
            )

            show_asset(
                IMAGE_FILES[name],
                "Illustrative reference image"
            )

            st.markdown(
                f'<div class="class-title">{name}</div>'
                f'<div class="class-desc">{description}</div>'
                '</div>',
                unsafe_allow_html=True
            )

    st.markdown("")

    st.info(
        "Open Analyze X-ray to upload an image and explore "
        "the model prediction and Grad-CAM visualization."
    )


# =====================================================
# ANALYZE X-RAY
# =====================================================

elif page == "Analyze X-ray":

    st.markdown(
        '<div class="section-title">Bone Tumor Image Analysis</div>'
        '<div class="section-caption">'
        'Upload an X-ray image to explore the model classification.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="upload-box">',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Upload bone X-ray",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is None:

        st.markdown("")
        st.markdown("""
        <div class="workflow" style="
            text-align:center;padding:38px;">
            <div style="font-size:50px;">🩻</div>
            <div class="step-title" style="font-size:19px;">
                Bone Imaging Workspace
            </div>
            <div class="step-desc">
                Upload a JPG or PNG X-ray to begin
                the classification and explainability workflow.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        try:

            original = Image.open(uploaded).convert("RGB")
            tensor = prepare_image(original)

            with st.spinner(
                "Processing image and generating Grad-CAM..."
            ):

                model = load_model()

                scores = np.asarray(
                    model.predict(tensor, verbose=0)[0]
                )

                if scores.shape != (3,) or not np.all(
                    np.isfinite(scores)
                ):
                    raise ValueError(
                        "Expected three finite model scores."
                    )

                if (
                    np.any(scores < 0)
                    or np.any(scores > 1)
                    or not np.isclose(scores.sum(), 1.0, atol=0.02)
                ):
                    raise ValueError(
                        "Expected three-class softmax outputs. "
                        "Verify the model architecture and output."
                    )

                index = int(np.argmax(scores))
                prediction = CLASSES[index]

                heatmap = make_gradcam(
                    model, tensor, index
                )

                overlay = create_overlay(
                    tensor, heatmap
                )

            st.markdown(
                '<div class="section-title">Visual Analysis</div>',
                unsafe_allow_html=True
            )

            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Original X-ray**")
                st.image(
                    original,
                    use_container_width=True
                )

            with c2:
                st.markdown("**Grad-CAM Visualization**")
                st.image(
                    overlay,
                    use_container_width=True
                )

            st.caption(
                "Grad-CAM highlights image regions that influenced "
                "the selected model score. It does not establish "
                "the presence or location of a tumor."
            )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Model Prediction</div>',
                unsafe_allow_html=True
            )

            highest = float(scores[index])

            st.markdown(f"""
            <div class="result-box">
                <div class="result-heading">
                    MODEL-PREDICTED CLASS
                </div>
                <div class="result-class">
                    {prediction}
                </div>
                <div style="color:#b0c4b6;font-size:13px;">
                    Highest model score: {highest:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if highest < LOW_SCORE_THRESHOLD:
                st.warning(
                    "The highest model score is below the provisional "
                    "0.60 threshold. This is not a validated uncertainty "
                    "or diagnostic confidence measure."
                )

            st.markdown(
                '<div class="section-title">Class-wise Scores</div>',
                unsafe_allow_html=True
            )

            cols = st.columns(3)

            for col, name, score in zip(
                cols, CLASSES, scores
            ):
                with col:
                    st.metric(name, f"{float(score):.1%}")

            for name, score in zip(CLASSES, scores):

                percentage = float(score) * 100

                st.markdown(f"""
                <div style="
                    display:flex;
                    justify-content:space-between;
                    color:#dce7df;
                    font-size:13px;">
                    <b>{name}</b>
                    <span>{percentage:.1f}%</span>
                </div>
                <div class="score-track">
                    <div class="score-fill"
                         style="width:{percentage}%;"></div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # EXPORT

            report = f"""
OSTEOXAI - ANALYSIS SUMMARY
===========================

Date: {datetime.now().strftime("%d-%m-%Y %H:%M")}

Model-predicted class: {prediction}
Highest model score: {highest:.2%}

Class-wise scores:
Normal: {scores[0]:.2%}
Benign: {scores[1]:.2%}
Malignant: {scores[2]:.2%}

Architecture: EfficientNetB0
Learning: Transfer Learning and Fine-Tuning
Explainability: Grad-CAM

DISCLAIMER:
Academic and research prototype only.
Not intended for clinical diagnosis or medical decisions.
Model scores are not calibrated diagnostic probabilities.
"""

            st.download_button(
                "↓ Download Analysis Summary",
                report,
                file_name="OsteoXAI_Report.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as exc:
            st.error(f"Analysis error: {exc}")


# =====================================================
# ABOUT
# =====================================================

elif page == "About":

    st.markdown(
        '<div class="section-title">About OsteoXAI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">EXPLAINABLE DEEP LEARNING</div>
        <h1>Bone Imaging <span>Intelligence.</span></h1>
        <p>
            OsteoXAI is an academic research prototype
            exploring three-class bone X-ray image classification
            using transfer learning and explainable AI.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Research Architecture</div>',
        unsafe_allow_html=True
    )

    details = [
        ("Model Architecture", "EfficientNetB0"),
        ("Learning Strategy", "Transfer Learning + Fine-Tuning"),
        ("Input Resolution", "224 × 224"),
        ("Output Classes", "Normal / Benign / Malignant"),
        ("Explainability", "Grad-CAM")
    ]

    for label, value in details:

        st.markdown(f"""
        <div class="workflow" style="
            min-height:0;
            display:flex;
            justify-content:space-between;
            margin-bottom:8px;">
            <span style="color:#a9b9b0;">{label}</span>
            <b style="color:#dce9df;">{value}</b>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Research Disclaimer</div>',
        unsafe_allow_html=True
    )

    st.info(
        "OsteoXAI is developed strictly for academic and research "
        "purposes. It is an experimental prototype and is not a "
        "medical device. It must not be used for clinical diagnosis, "
        "screening, treatment or medical decision-making."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <div style="font-size:19px;font-weight:800;color:#a9d2b7;">
        🦴 OSTEOXAI
    </div>
    BONE TUMOR CLASSIFICATION · EXPLAINABLE AI
    <br>
    EfficientNetB0 · Grad-CAM · Deep Learning
    <br><br>
    Academic and research purposes only.
    Not intended for clinical diagnosis or medical decision-making.
</div>
""", unsafe_allow_html=True)


