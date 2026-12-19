
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path
import html

# =========================================================
# CONFIGURATION
# =========================================================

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

# =========================================================
# THEME
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 85% 10%, #1c3530 0%, transparent 35%),
        linear-gradient(135deg, #101515, #171c1c 55%, #101514);
    color: #e2e9e5;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #e5eee9 !important;
}

p {
    color: #aab8b1;
}

section[data-testid="stFileUploader"] {
    background: #1c2523;
    border: 1px dashed #638b78;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stFileUploader"] label {
    color: #dce8e0;
}

.stButton > button {
    background: #82ad96;
    color: #101815;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 24px;
}

.stButton > button:hover {
    background: #a2c8b1;
    color: #101815;
}

div[data-testid="stMetric"] {
    background: #202a28;
    border: 1px solid #344940;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stProgress"] > div {
    background: #34443e;
}

div[data-testid="stProgress"] div[role="progressbar"] {
    background: #82ad96;
}

hr {
    border-color: #34413d;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

.hero {
    background: linear-gradient(115deg, #202a28, #151d1c 70%);
    border: 1px solid #3c5148;
    border-radius: 22px;
    padding: 42px;
    min-height: 320px;
    position: relative;
    overflow: hidden;
}

.eyebrow {
    color: #8fbea4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(35px, 5vw, 58px);
    line-height: 1.12;
    font-weight: 700;
    color: #eaf1ec;
    margin: 22px 0 15px;
}

.hero-title span {
    color: #8fbea4;
}

.hero-description {
    font-size: 15px;
    line-height: 1.9;
    max-width: 560px;
    color: #b0bdb6;
}

.visual-panel {
    background: linear-gradient(145deg, #26332f, #141b1a);
    border: 1px solid #40574d;
    border-radius: 20px;
    padding: 18px;
    min-height: 300px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.section-label {
    color: #8fbea4;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}

.info-card {
    background: linear-gradient(145deg, #202a28, #191f1e);
    border: 1px solid #35463f;
    border-radius: 15px;
    padding: 23px;
    height: 100%;
    min-height: 165px;
}

.info-card h3 {
    font-size: 19px;
    margin: 12px 0 8px;
}

.info-card p {
    font-size: 13px;
    line-height: 1.7;
}

.class-card {
    background: #1c2523;
    border: 1px solid #3b4b44;
    border-radius: 15px;
    padding: 20px;
    min-height: 180px;
}

.class-card h3 {
    font-size: 20px;
}

.class-card p {
    font-size: 13px;
    line-height: 1.7;
}

.green-line {
    height: 3px;
    background: #82ad96;
    border-radius: 5px;
    margin-bottom: 17px;
}

.result-panel {
    background: #202a28;
    border: 1px solid #43584d;
    padding: 24px;
    border-radius: 16px;
}

.small-note {
    font-size: 11px;
    color: #8d9d94;
    line-height: 1.7;
}

.stTabs [data-baseweb="tab"] {
    color: #aab8b1;
}

.stTabs [aria-selected="true"] {
    color: #9ac8ad !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# ORIGINAL MEDICAL SVG VISUAL
# =========================================================

def hero_visual():

    return """
    <svg viewBox="0 0 500 340"
         xmlns="http://www.w3.org/2000/svg"
         width="100%">

      <defs>
        <radialGradient id="glow">
          <stop offset="0%" stop-color="#78b79b" stop-opacity=".25"/>
          <stop offset="100%" stop-color="#78b79b" stop-opacity="0"/>
        </radialGradient>

        <filter id="blur">
          <feGaussianBlur stdDeviation="9"/>
        </filter>
      </defs>

      <circle cx="250" cy="165" r="150"
              fill="url(#glow)"/>

      <!-- Radiographic image panel -->
      <rect x="115" y="25" width="270" height="285"
            rx="15" fill="#101918"
            stroke="#59796a" stroke-width="1.5"/>

      <rect x="128" y="38" width="244" height="259"
            rx="10" fill="#172421"/>

      <!-- Radiographic bone silhouette -->
      <path d="
        M239 65
        C219 80 220 101 229 119
        L242 150
        C250 169 251 187 239 207
        L220 245
        C209 267 224 280 244 268
        L258 244
        C270 224 270 205 262 185
        L253 153
        C247 133 254 112 267 94
        C280 75 262 55 239 65Z"
        fill="#a9c5b7"
        opacity=".8"
        stroke="#d5e9dd"
        stroke-width="2"/>

      <!-- Tumour-like highlighted region -->
      <ellipse cx="252" cy="160" rx="24" ry="31"
               fill="#c27d70" opacity=".25"
               filter="url(#blur)"/>

      <ellipse cx="252" cy="160" rx="14" ry="22"
               fill="none" stroke="#d48a7c"
               stroke-width="2.5" stroke-dasharray="4 3"/>

      <circle cx="252" cy="160" r="4"
              fill="#d48a7c"/>

      <!-- AI connection points -->
      <g stroke="#86b79d" stroke-width="1.2"
         opacity=".8" fill="none">

        <path d="M252 160 L335 110 L354 80"/>
        <path d="M252 160 L340 205 L355 235"/>
        <path d="M252 160 L166 112 L145 85"/>
        <path d="M252 160 L166 215 L145 240"/>

      </g>

      <g fill="#9acbb0">
        <circle cx="335" cy="110" r="4"/>
        <circle cx="354" cy="80" r="4"/>
        <circle cx="340" cy="205" r="4"/>
        <circle cx="355" cy="235" r="4"/>
        <circle cx="166" cy="112" r="4"/>
        <circle cx="145" cy="85" r="4"/>
        <circle cx="166" cy="215" r="4"/>
        <circle cx="145" cy="240" r="4"/>
      </g>

      <g fill="#a8c4b5" font-size="9"
         font-family="sans-serif" letter-spacing="1.2">
        <text x="130" y="19">RADIOGRAPHIC ANALYSIS</text>
        <text x="290" y="326">AI FEATURE MAP</text>
      </g>

    </svg>
    """


# =========================================================
# CLASSIFICATION ILLUSTRATIONS
# =========================================================

def classification_visual(kind):

    configs = {
        "Normal": {
            "color": "#83b99c",
            "label": "NORMAL BONE",
            "shape": """
                <path d="M95 30 C75 40 75 65 88 84
                L108 115 L88 148 C77 170 95 186
                113 172 L143 130 L158 91
                L143 50 C130 29 112 22 95 30Z"
                fill="#b7cec1" opacity=".8"/>
                <path d="M105 60 L132 90 L111 125"
                stroke="#e0eee5" stroke-width="3"
                fill="none" opacity=".7"/>
            """
        },

        "Benign": {
            "color": "#c6ae76",
            "label": "BENIGN LESION",
            "shape": """
                <path d="M95 30 C75 40 75 65 88 84
                L108 115 L88 148 C77 170 95 186
                113 172 L143 130 L158 91
                L143 50 C130 29 112 22 95 30Z"
                fill="#b7cec1" opacity=".8"/>
                <ellipse cx="121" cy="99" rx="18" ry="24"
                fill="#d3b979" opacity=".6"/>
                <ellipse cx="121" cy="99" rx="18" ry="24"
                fill="none" stroke="#ead4a1"
                stroke-width="2"/>
            """
        },

        "Malignant": {
            "color": "#c77f7f",
            "label": "MALIGNANT LESION",
            "shape": """
                <path d="M95 30 C75 40 75 65 88 84
                L108 115 L88 148 C77 170 95 186
                113 172 L143 130 L158 91
                L143 50 C130 29 112 22 95 30Z"
                fill="#b7cec1" opacity=".8"/>
                <path d="M118 75 L134 88 L147 83
                L140 104 L151 120 L128 116
                L111 135 L104 111 L89 102
                L110 93Z"
                fill="#ca817d" opacity=".85"/>
            """
        }
    }

    item = configs[kind]

    return f"""
    <svg viewBox="0 0 250 200"
         width="100%"
         xmlns="http://www.w3.org/2000/svg">

      <rect x="8" y="8" width="234" height="184"
            rx="13" fill="#121b19"
            stroke="#3a5147"/>

      <rect x="20" y="20" width="210" height="160"
            rx="9" fill="#1c2925"/>

      {item["shape"]}

      <path d="M185 45 L207 45 L207 67"
            stroke="{item['color']}"
            fill="none" stroke-width="2"/>

      <circle cx="207" cy="67" r="3"
              fill="{item['color']}"/>

      <text x="125" y="172"
            text-anchor="middle"
            font-size="9"
            letter-spacing="2"
            fill="{item['color']}"
            font-family="sans-serif">
        {item["label"]}
      </text>

    </svg>
    """


# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "osteoxai_best.keras is missing from the repository."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def prepare_image(image):

    image = image.convert("RGB")
    arr = np.asarray(image)

    tensor = tf.convert_to_tensor(
        arr, dtype=tf.float32
    )

    tensor = tf.image.resize_with_pad(
        tensor, IMAGE_SIZE, IMAGE_SIZE
    )

    return tf.expand_dims(tensor, axis=0)


# =========================================================
# GRAD-CAM
# =========================================================

def find_backbone(model):

    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "efficientnet" in layer.name.lower()
    ]

    if not candidates:
        raise ValueError(
            "EfficientNet backbone was not found."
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

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise ValueError("Grad-CAM gradients unavailable.")

    weights = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    feature_map = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_map * weights, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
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

    colored = cm.jet(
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


# =========================================================
# HEADER / NAVIGATION
# =========================================================

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    <div style="font-family:Space Grotesk;
                font-size:25px;font-weight:700;">
        OSTEO<span style="color:#8fbea4">XAI</span>
    </div>
    <div class="section-label">
        BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)

with col2:
    page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed"
    )

st.markdown("<hr>", unsafe_allow_html=True)


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    left, right = st.columns([1.25, 0.85], gap="large")

    with left:

        st.markdown("""
        <div class="hero">

        <div class="eyebrow">
        AI-POWERED MEDICAL IMAGE RESEARCH
        </div>

        <div class="hero-title">
        Understanding<br>
        Bone Tumors with<br>
        <span>Explainable AI.</span>
        </div>

        <div class="hero-description">
        An explainable deep learning research prototype
        for three-class bone X-ray image classification.
        Explore Normal, Benign and Malignant categories
        through image-based predictions and visual explanations.
        </div>

        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("Start X-ray Analysis →"):
            st.session_state["page"] = "Analyze X-ray"
            st.rerun()

    with right:

        st.markdown(
            f"""
            <div class="visual-panel">
                {hero_visual()}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-label">01 / MODEL OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Three-Class Classification")

    st.write(
        "The model explores three categories of bone X-ray images."
    )

    cols = st.columns(3, gap="medium")

    descriptions = {
        "Normal": "Reference category representing normal bone appearance.",
        "Benign": "Non-malignant bone lesion classification category.",
        "Malignant": "Malignant bone lesion classification category."
    }

    for col, name in zip(cols, CLASS_NAMES):

        with col:

            st.markdown(
                f"""
                <div class="class-card">
                    <div class="green-line"
                    style="background:{
                        {'Normal':'#83b99c',
                         'Benign':'#c6ae76',
                         'Malignant':'#c77f7f'}[name]
                    }"></div>
                    {classification_visual(name)}
                    <h3>{name}</h3>
                    <p>{descriptions[name]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("## Analysis Workflow")

    workflow = st.columns(4)

    steps = [
        ("01", "Image Input", "Upload a bone X-ray image."),
        ("02", "Deep Learning", "EfficientNetB0 image processing."),
        ("03", "Explainability", "Generate Grad-CAM visual maps."),
        ("04", "Classification", "Explore three model classes.")
    ]

    for col, (number, title, description) in zip(workflow, steps):

        with col:

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="section-label">
                    {number} / STEP
                    </div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <div class="section-label">RESEARCH ARCHITECTURE</div>
        <h3>EfficientNetB0 + Transfer Learning</h3>
        <p>
        ImageNet-pretrained convolutional backbone,
        fine-tuning and a three-class classification head,
        supported by Grad-CAM visual explanations.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# ANALYSIS PAGE
# =========================================================

elif page == "Analyze X-ray":

    st.markdown("## Bone X-ray Analysis")

    st.write(
        "Upload a JPEG or PNG bone X-ray image to explore "
        "the model's classification and visual explanation."
    )

    uploaded = st.file_uploader(
        "Upload X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:

            pil_image = Image.open(uploaded).convert("RGB")

            st.markdown("### Image Preview")

            st.image(
                pil_image,
                use_container_width=True
            )

            if st.button("Run Classification →"):

                with st.spinner(
                    "Processing image through EfficientNetB0..."
                ):

                    model = load_model()

                    input_tensor = prepare_image(pil_image)

                    scores = model.predict(
                        input_tensor,
                        verbose=0
                    )[0]

                    predicted_index = int(
                        np.argmax(scores)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    heatmap = make_gradcam(
                        model,
                        input_tensor,
                        predicted_index
                    )

                    overlay = overlay_heatmap(
                        input_tensor,
                        heatmap
                    )

                st.markdown("---")

                st.markdown("## Classification Result")

                st.markdown(
                    f"""
                    <div class="result-panel">
                        <div class="section-label">
                        MODEL PREDICTION
                        </div>
                        <h1 style="font-size:36px;">
                        {html.escape(predicted_class)}
                        </h1>
                        <p>
                        Highest-scoring category predicted
                        by the research model.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("<br>", unsafe_allow_html=True)

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("### Original X-ray")

                    st.image(
                        pil_image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown("### Grad-CAM Visualization")

                    st.image(
                        overlay,
                        use_container_width=True
                    )

                st.markdown("---")

                st.markdown("## Class Score Distribution")

                for name, score in zip(CLASS_NAMES, scores):

                    score = float(score)

                    st.write(
                        f"**{name}** — {score:.1%}"
                    )

                    st.progress(
                        min(max(score, 0.0), 1.0)
                    )

                max_score = float(scores[predicted_index])

                if max_score < LOW_SCORE_THRESHOLD:

                    st.warning(
                        "The highest model score is below "
                        "the provisional display threshold. "
                        "Interpret the output cautiously."
                    )

                st.markdown("---")

                st.markdown("""
                <div class="info-card">
                    <div class="section-label">
                    VISUAL EXPLAINABILITY
                    </div>
                    <h3>About Grad-CAM</h3>
                    <p>
                    The heatmap highlights image regions that
                    contribute to the selected model class score.
                    It is an exploratory visualization and does
                    not establish a clinically meaningful lesion.
                    </p>
                </div>
                """, unsafe_allow_html=True)

        except Exception as exc:

            st.error(
                f"Image processing failed: {exc}"
            )

            st.exception(exc)


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">RESEARCH PROJECT</div>
        <div class="hero-title">
        Explainable AI for<br>
        <span>Bone Tumor Classification.</span>
        </div>
        <div class="hero-description">
        OsteoXAI explores deep learning-based
        classification of bone X-ray images into
        Normal, Benign and Malignant categories.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Technical Overview")

    st.markdown("""
    - **Architecture:** EfficientNetB0
    - **Learning strategy:** Transfer Learning and Fine-Tuning
    - **Input resolution:** 224 × 224 pixels
    - **Output:** Three-class classification
    - **Explainability:** Gradient-weighted Class Activation Mapping (Grad-CAM)
    """)

    st.markdown("### Research Disclaimer")

    st.markdown("""
    OsteoXAI is an educational and research-oriented
    deep learning prototype. Its predictions and visual
    explanations are experimental and are not clinically
    validated. It is not intended for diagnosis, screening,
    treatment selection or clinical decision-making.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("<br><hr>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;padding:12px;">

<div style="font-family:Space Grotesk;
            font-size:20px;font-weight:700;">
OSTEO<span style="color:#8fbea4">XAI</span>
</div>

<div class="small-note">
EXPLAINABLE AI · BONE TUMOR CLASSIFICATION · RESEARCH PROTOTYPE
</div>

<div class="small-note" style="margin-top:12px;">
Experimental research tool. Not for clinical use.
</div>

</div>
""", unsafe_allow_html=True)


