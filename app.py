
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Imaging Intelligence",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "osteoxai_best.keras"
ASSET_DIR = BASE_DIR / "assets"
HERO_IMAGE = ASSET_DIR / "hero_xray.jpg"

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60


# ==========================================================
# 2. PREMIUM DARK MEDICAL DESIGN
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0c1210;
    --panel: #151f1a;
    --panel2: #1b2922;
    --green: #82b895;
    --light: #e1eee4;
    --muted: #91a69a;
    --border: #30483a;
}

.stApp {
    background:
    radial-gradient(ellipse at 85% 5%, #1c382b 0%, transparent 35%),
    radial-gradient(ellipse at 0% 70%, #18271f 0%, transparent 35%),
    #0c1210;
    color: var(--light);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--light) !important;
}

p, label {
    color: #b1c2b6;
}

.top-brand {
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #dceee1;
}

.top-brand span {
    color: #83bd96;
}

.top-tag {
    color: #85a391;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero {
    position: relative;
    overflow: hidden;
    background:
    radial-gradient(circle at 85% 40%, #315c43 0%, transparent 32%),
    linear-gradient(110deg, #18251e, #101915 75%);
    border: 1px solid #395541;
    border-radius: 24px;
    padding: 45px 38px;
    margin-top: 20px;
    min-height: 290px;
}

.hero-kicker {
    color: #9dc9aa;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #e5f1e8;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(38px, 5vw, 60px);
    line-height: 1.08;
    font-weight: 800;
    letter-spacing: -2px;
    margin: 17px 0;
}

.hero-title span {
    color: #88bd98;
}

.hero-description {
    color: #a9bdb0;
    font-size: 15px;
    line-height: 1.8;
    max-width: 570px;
}

.hero-visual {
    font-size: 115px;
    text-align: center;
    filter: drop-shadow(0px 0px 30px #8bc79b55);
    padding: 20px;
}

.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 24px;
    font-weight: 800;
    color: #dcece0;
    margin-top: 35px;
    margin-bottom: 5px;
}

.section-sub {
    font-size: 13px;
    color: #82998a;
    margin-bottom: 20px;
}

.workflow-card {
    background: linear-gradient(145deg, #1b2b22, #141e19);
    border: 1px solid #344c3b;
    border-radius: 16px;
    padding: 20px 17px;
    min-height: 155px;
}

.workflow-icon {
    font-size: 28px;
    margin-bottom: 12px;
}

.workflow-number {
    font-size: 10px;
    color: #85b895;
    font-weight: 800;
    letter-spacing: 1px;
}

.workflow-title {
    color: #e1eee4;
    font-weight: 700;
    font-size: 15px;
    margin-top: 7px;
}

.workflow-desc {
    color: #94aa9a;
    font-size: 12px;
    margin-top: 5px;
    line-height: 1.5;
}

.class-card {
    border-radius: 16px;
    padding: 18px;
    background: #18251e;
    border: 1px solid #344b3b;
    min-height: 115px;
}

.class-number {
    color: #86b897;
    font-size: 10px;
    letter-spacing: 1px;
    font-weight: 800;
}

.class-name {
    color: #e2eee5;
    font-size: 19px;
    font-weight: 800;
    margin-top: 12px;
}

.class-desc {
    color: #9aafa0;
    font-size: 12px;
    margin-top: 4px;
}

.upload-panel {
    background: linear-gradient(145deg, #1b2b22, #131d18);
    border: 1px solid #426449;
    border-radius: 19px;
    padding: 22px;
}

.result-panel {
    background: linear-gradient(145deg, #1c3024, #142019);
    border: 1px solid #4a7054;
    border-radius: 18px;
    padding: 23px;
}

.result-label {
    color: #a3bba9;
    font-size: 11px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.result-value {
    font-family: 'Manrope', sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: #a9d6b5;
    margin: 8px 0;
}

.score-track {
    background: #293a30;
    border-radius: 20px;
    height: 9px;
    overflow: hidden;
    margin: 7px 0 17px;
}

.score-fill {
    height: 9px;
    border-radius: 20px;
    background: linear-gradient(90deg, #538a65, #a0d1ad);
}

div[data-testid="stFileUploader"] {
    background: #18271f;
    border: 1px dashed #63896d;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stImage"] img {
    border-radius: 13px;
}

.stButton > button,
.stDownloadButton > button {
    background: #315e42;
    border: 1px solid #679274;
    color: white;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #467b55;
    border-color: #9bc5a5;
    color: white;
}

div[data-testid="stMetric"] {
    background: #18271f;
    border: 1px solid #344d3c;
    border-radius: 13px;
    padding: 15px;
}

div[data-testid="stMetricValue"] {
    color: #a7d4b4;
}

div[data-testid="stProgress"] > div > div {
    background: #83b993;
}

div[data-testid="stProgress"] {
    background: #29392e;
}

div[data-testid="stTabs"] button {
    color: #b4c8b9;
}

hr {
    border-color: #304438;
}

.footer {
    text-align: center;
    color: #81988a;
    font-size: 12px;
    line-height: 1.9;
    padding: 25px 0;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. MODEL LOADING
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "osteoxai_best.keras is missing from the repository root."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================================
# 4. IMAGE PREPROCESSING
# ==========================================================

def prepare_image(image):

    image = image.convert("RGB")

    arr = np.asarray(image)

    tensor = tf.convert_to_tensor(
        arr,
        dtype=tf.float32
    )

    tensor = tf.image.resize_with_pad(
        tensor,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Maintain the original 0-255 training input range.

    return tf.expand_dims(tensor, axis=0)


# ==========================================================
# 5. GRAD-CAM
# ==========================================================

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

        raise ValueError(
            "EfficientNet backbone could not be identified."
        )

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
        outputs=[
            last_conv.output,
            backbone.output
        ]
    )

    with tf.GradientTape() as tape:

        x = image_batch
        conv_outputs = None

        for layer in model.layers:

            if isinstance(layer, tf.keras.layers.InputLayer):
                continue

            if layer.name == backbone.name:

                conv_outputs, x = feature_model(
                    x,
                    training=False
                )

            else:

                x = layer(
                    x,
                    training=False
                )

        predictions = x

        class_score = predictions[:, class_index]

    if conv_outputs is None:
        raise ValueError("Grad-CAM feature map unavailable.")

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:
        raise ValueError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    feature_map = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_map * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


def create_overlay(image_tensor, heatmap):

    base = image_tensor[0].numpy()

    base = np.clip(
        base,
        0,
        255
    ).astype(np.uint8)

    heatmap_img = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    colored = cm.get_cmap("jet")(
        np.asarray(heatmap_img) / 255.0
    )[..., :3]

    colored = np.uint8(255 * colored)

    overlay = np.uint8(
        np.clip(
            0.62 * base + 0.38 * colored,
            0,
            255
        )
    )

    return Image.fromarray(overlay)


# ==========================================================
# 6. HEADER AND NAVIGATION
# ==========================================================

header_left, header_right = st.columns([2, 1])

with header_left:

    st.markdown(
        '<div class="top-brand">🦴 OSTEO<span>XAI</span></div>'
        '<div class="top-tag">INTELLIGENT BONE IMAGING</div>',
        unsafe_allow_html=True
    )

with header_right:

    page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed"
    )


# ==========================================================
# 7. HOME PAGE
# ==========================================================

if page == "Home":

    hero_left, hero_right = st.columns([1.5, 1])

    with hero_left:

        st.markdown("""
        <div class="hero">
            <div class="hero-kicker">
                AI-POWERED MEDICAL IMAGE RESEARCH
            </div>
            <div class="hero-title">
                See Beyond<br>
                the <span>Image.</span>
            </div>
            <div class="hero-description">
                An explainable deep learning platform for
                three-class bone X-ray image classification.
                Explore image analysis, model predictions and
                visual explanations.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with hero_right:

        st.markdown(
            """
            <div class="hero" style="
                height:290px;
                display:flex;
                align-items:center;
                justify-content:center;
                padding:15px;">
                <div class="hero-visual">🦴</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if HERO_IMAGE.exists():

            st.image(
                str(HERO_IMAGE),
                use_container_width=True
            )

    st.markdown(
        '<div class="section-heading">The Analysis Workflow</div>'
        '<div class="section-sub">From X-ray input to explainable AI output.</div>',
        unsafe_allow_html=True
    )

    steps = [
        ("01", "📤", "Image Upload", "Upload a bone X-ray image."),
        ("02", "🧠", "AI Processing", "EfficientNetB0-based image analysis."),
        ("03", "🔬", "Visual Explanation", "Generate Grad-CAM heatmaps."),
        ("04", "📊", "Classification", "Explore the three model classes.")
    ]

    cols = st.columns(4)

    for col, step in zip(cols, steps):

        with col:

            st.markdown(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">{step[0]} / STEP</div>
                    <div class="workflow-icon">{step[1]}</div>
                    <div class="workflow-title">{step[2]}</div>
                    <div class="workflow-desc">{step[3]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-heading">Three-Class Classification</div>'
        '<div class="section-sub">The model predicts one of three image categories.</div>',
        unsafe_allow_html=True
    )

    categories = [
        ("01", "NORMAL", "Normal class"),
        ("02", "BENIGN", "Benign class"),
        ("03", "MALIGNANT", "Malignant class")
    ]

    cols = st.columns(3)

    for col, item in zip(cols, categories):

        with col:

            st.markdown(
                f"""
                <div class="class-card">
                    <div class="class-number">CLASS {item[0]}</div>
                    <div class="class-name">{item[1]}</div>
                    <div class="class-desc">{item[2]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("")

    st.info(
        "Ready to explore? Open Analyze X-ray from the top navigation "
        "to upload an image."
    )


# ==========================================================
# 8. ANALYSIS PAGE
# ==========================================================

elif page == "Analyze X-ray":

    st.markdown(
        '<div class="section-heading">Bone X-ray Analysis</div>'
        '<div class="section-sub">'
        'Upload an image to generate a three-class prediction and Grad-CAM explanation.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="upload-panel">',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Choose your bone X-ray image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG."
    )

    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is None:

        st.markdown("")

        st.markdown("""
        <div class="workflow-card" style="text-align:center;padding:35px;">
            <div style="font-size:45px;">🩻</div>
            <div class="workflow-title" style="font-size:20px;">
                Your Imaging Workspace
            </div>
            <div class="workflow-desc">
                Upload a bone X-ray image to begin the analysis.
                Your image will be processed using the trained
                EfficientNetB0 model.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        try:

            original_image = Image.open(
                uploaded
            ).convert("RGB")

            image_tensor = prepare_image(
                original_image
            )

            with st.spinner(
                "Analyzing X-ray and generating visual explanation..."
            ):

                model = load_model()

                scores = np.asarray(
                    model.predict(
                        image_tensor,
                        verbose=0
                    )[0]
                )

                if scores.shape != (3,) or not np.all(np.isfinite(scores)):
                    raise ValueError(
                        "Model output must contain three finite class scores."
                    )

                if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(
                    np.sum(scores), 1.0, atol=0.02
                ):
                    raise ValueError(
                        "Expected three-class softmax scores. "
                        "Check the model output layer."
                    )

                predicted_index = int(
                    np.argmax(scores)
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                max_score = float(
                    scores[predicted_index]
                )

                heatmap = make_gradcam(
                    model,
                    image_tensor,
                    predicted_index
                )

                overlay = create_overlay(
                    image_tensor,
                    heatmap
                )

            # ORIGINAL IMAGE AND GRAD-CAM

            st.markdown(
                '<div class="section-heading">Visual Analysis</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**01 / Original X-ray**")

                st.image(
                    original_image,
                    use_container_width=True
                )

            with col2:

                st.markdown("**02 / Grad-CAM Explanation**")

                st.image(
                    overlay,
                    use_container_width=True
                )

            st.caption(
                "Grad-CAM highlights image regions that influence "
                "the selected model class score. It does not establish "
                "clinical significance."
            )

            st.markdown("---")

            # PREDICTION

            st.markdown(
                '<div class="section-heading">Classification Result</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="result-panel">
                    <div class="result-label">
                        MODEL-PREDICTED CLASS
                    </div>
                    <div class="result-value">
                        {predicted_class}
                    </div>
                    <div style="color:#a8c2ae;font-size:13px;">
                        Highest model score: {max_score:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if max_score < LOW_SCORE_THRESHOLD:

                st.warning(
                    "The highest model score is below the provisional "
                    "0.60 threshold. This is not a validated uncertainty "
                    "measure or clinical confidence estimate."
                )

            # CLASS SCORES

            st.markdown(
                '<div class="section-heading">Class-wise Model Scores</div>',
                unsafe_allow_html=True
            )

            score_cols = st.columns(3)

            for i, col in enumerate(score_cols):

                with col:

                    st.metric(
                        CLASS_NAMES[i],
                        f"{float(scores[i]):.1%}"
                    )

            for name, score in zip(
                CLASS_NAMES,
                scores
            ):

                percentage = float(score) * 100

                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;">
                        <span style="color:#d9e9dd;font-size:13px;">
                            {name}
                        </span>
                        <span style="color:#a5cdb0;font-size:13px;">
                            {percentage:.1f}%
                        </span>
                    </div>
                    <div class="score-track">
                        <div class="score-fill"
                             style="width:{percentage}%;"></div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # IMAGE DETAILS

            st.markdown(
                '<div class="section-heading">Image Information</div>',
                unsafe_allow_html=True
            )

            a, b, c = st.columns(3)

            a.metric("Width", f"{original_image.width} px")
            b.metric("Height", f"{original_image.height} px")
            c.metric("Input", uploaded.type.split("/")[-1].upper())

            # DOWNLOAD SUMMARY

            st.markdown("---")

            st.markdown(
                '<div class="section-heading">Export Analysis</div>',
                unsafe_allow_html=True
            )

            report = f"""
OSTEOXAI
BONE X-RAY CLASSIFICATION SUMMARY
==================================

Date: {datetime.now().strftime("%d-%m-%Y %H:%M")}

Predicted class: {predicted_class}
Highest model score: {max_score:.2%}

CLASS-WISE MODEL SCORES
-----------------------
Normal: {scores[0]:.2%}
Benign: {scores[1]:.2%}
Malignant: {scores[2]:.2%}

MODEL
-----
Architecture: EfficientNetB0
Approach: Transfer Learning and Fine-Tuning
Explainability: Grad-CAM
Input size: 224 x 224

DISCLAIMER
----------
Experimental academic research prototype.
Not intended for clinical diagnosis or medical decision-making.
Model scores are not calibrated diagnostic probabilities.
"""

            st.download_button(
                "↓ Download Analysis Summary",
                data=report,
                file_name="OsteoXAI_Analysis.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as exc:

            st.error(
                f"Analysis could not be completed: {exc}"
            )


# ==========================================================
# 9. ABOUT PAGE
# ==========================================================

elif page == "About":

    st.markdown(
        '<div class="section-heading">About OsteoXAI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="workflow-card" style="padding:28px;">
        <div class="hero-kicker">EXPLAINABLE DEEP LEARNING</div>
        <div class="hero-title" style="font-size:36px;">
            Intelligence meets<br><span>Medical Imaging.</span>
        </div>
        <div class="hero-description">
            OsteoXAI is an academic research prototype for
            three-class bone X-ray image classification.
            It combines transfer learning, fine-tuning and
            visual explainability to explore model predictions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Research Architecture</div>',
        unsafe_allow_html=True
    )

    items = [
        ("Architecture", "EfficientNetB0"),
        ("Learning Strategy", "Transfer Learning + Fine-Tuning"),
        ("Input Resolution", "224 × 224 × 3"),
        ("Classification", "Normal / Benign / Malignant"),
        ("Explainability", "Grad-CAM")
    ]

    for label, value in items:

        st.markdown(
            f"""
            <div style="
                background:#18251e;
                border:1px solid #304638;
                border-radius:10px;
                padding:13px 17px;
                margin-bottom:8px;
                display:flex;
                justify-content:space-between;
                gap:15px;">
                <span style="color:#91a99a;">{label}</span>
                <b style="color:#dcece0;text-align:right;">{value}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-heading">Research Disclaimer</div>',
        unsafe_allow_html=True
    )

    st.info(
        "OsteoXAI is developed strictly for academic and research "
        "purposes. It is an experimental prototype and is not intended "
        "for clinical diagnosis, screening, treatment decisions or "
        "medical decision-making."
    )


# ==========================================================
# 10. FOOTER
# ==========================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <div style="font-size:18px;font-weight:800;color:#a8cbb2;">
        🦴 OSTEOXAI
    </div>
    <div>
        Explainable AI · EfficientNetB0 · Grad-CAM
    </div>
    <br>
    Developed strictly for academic and research purposes.
    <br>
    Not intended for clinical diagnosis or medical decision-making.
</div>
""", unsafe_allow_html=True)







  

  
   
     
      
       
