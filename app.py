
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Classification",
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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 5%, #263d35 0%, transparent 36%),
        linear-gradient(135deg, #101514, #191e1d 55%, #111716);
    color: #e5ece8;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #e7eee9 !important;
    font-weight: 700 !important;
}

p, li {
    color: #aebbb4;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #e7eee9;
}

.brand span {
    color: #85b99e;
}

.brand-sub {
    font-size: 10px;
    color: #86a797;
    letter-spacing: 4px;
    font-weight: 700;
    margin-top: 3px;
}

.eyebrow {
    color: #86b99e;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 15px;
}

.hero {
    background: linear-gradient(120deg, #202a27, #17221f);
    border: 1px solid #40534a;
    border-radius: 22px;
    padding: 43px;
    min-height: 310px;
}

.hero h1 {
    font-size: 49px;
    line-height: 1.12;
    margin-bottom: 16px;
}

.hero h1 span {
    color: #91c5a7;
}

.hero p {
    font-size: 15px;
    line-height: 1.9;
    max-width: 590px;
}

.hero-visual {
    background: radial-gradient(circle, #314a40, #17201d 72%);
    border: 1px solid #40564b;
    border-radius: 22px;
    min-height: 310px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
}

.section-label {
    color: #91bda4;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.info-card {
    background: #202725;
    border: 1px solid #394942;
    border-radius: 16px;
    padding: 23px;
    height: 100%;
}

.info-card h3 {
    font-size: 19px;
    margin-top: 12px;
}

.info-card p {
    font-size: 13px;
    line-height: 1.7;
}

.class-card {
    background: linear-gradient(145deg, #222a28, #191f1d);
    border: 1px solid #3b4943;
    border-radius: 17px;
    padding: 24px;
    min-height: 245px;
}

.class-card.normal {
    border-top: 4px solid #79b99b;
}

.class-card.benign {
    border-top: 4px solid #c7ad75;
}

.class-card.malignant {
    border-top: 4px solid #c87979;
}

.class-card h3 {
    margin-top: 15px;
    font-size: 21px;
}

.class-card p {
    font-size: 13px;
    line-height: 1.7;
}

.class-number {
    color: #8eae9c;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.visual-panel {
    background: #1c2421;
    border: 1px solid #405047;
    border-radius: 18px;
    padding: 22px;
}

.step-number {
    color: #8dc1a3;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.result-card {
    background: #202a26;
    border: 1px solid #52695c;
    border-radius: 16px;
    padding: 25px;
}

div[data-testid="stFileUploader"] {
    background: #202925;
    border: 1px dashed #759d85;
    border-radius: 15px;
    padding: 20px;
}

.stButton > button {
    background: #709e83;
    color: #101915;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 24px;
}

.stButton > button:hover {
    background: #94c4a6;
    color: #101915;
}

div[data-testid="stProgressBar"] > div > div {
    background-color: #86b99e;
}

hr {
    border-color: #35423c;
}

.footer {
    text-align: center;
    color: #83938a;
    font-size: 11px;
    letter-spacing: 1px;
    padding: 25px 0;
}

div[data-testid="stMetric"] {
    background: #202925;
    border: 1px solid #405047;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# ILLUSTRATIONS - SVG
# =========================================================

bone_illustration = """
<svg viewBox="0 0 360 260" width="100%" xmlns="http://www.w3.org/2000/svg">
<defs>
<radialGradient id="glow">
<stop offset="0%" stop-color="#80c5a2" stop-opacity=".35"/>
<stop offset="100%" stop-color="#80c5a2" stop-opacity="0"/>
</radialGradient>
</defs>
<circle cx="180" cy="125" r="120" fill="url(#glow)"/>
<g transform="rotate(-28 180 125)">
<path d="M143 50 C116 24 83 43 91 70
C95 85 109 91 121 91
L121 168
C109 168 95 174 91 189
C83 216 116 235 143 209
L217 209
C244 235 277 216 269 189
C265 174 251 168 239 168
L239 91
C251 91 265 85 269 70
C277 43 244 24 217 50 Z"
fill="#d5e2dc" stroke="#9eb9aa" stroke-width="3"/>
<path d="M149 75 L149 187 M211 75 L211 187"
stroke="#91a99b" stroke-width="2" opacity=".6"/>
<path d="M158 93 Q180 110 202 93 M158 125 Q180 145 202 125 M158 157 Q180 176 202 157"
stroke="#92ad9d" fill="none" stroke-width="3" opacity=".7"/>
</g>
<circle cx="238" cy="88" r="17" fill="#bb7774" opacity=".9"/>
<circle cx="238" cy="88" r="25" stroke="#d28c82" fill="none" stroke-width="2" stroke-dasharray="4 5"/>
<text x="180" y="250" fill="#a5c6b1" text-anchor="middle" font-size="10" letter-spacing="3">BONE TUMOR IMAGING</text>
</svg>
"""

normal_visual = """
<svg viewBox="0 0 250 115" width="100%" xmlns="http://www.w3.org/2000/svg">
<rect width="250" height="115" rx="10" fill="#151d1b"/>
<g transform="translate(40 5)">
<path d="M38 13 C18 -3 0 13 13 30 L13 77 C0 94 18 110 38 94 L135 94 C155 110 173 94 160 77 L160 30 C173 13 155 -3 135 13 Z"
fill="#c8d7cf" stroke="#82b49a" stroke-width="2"/>
<path d="M45 26 L45 81 M128 26 L128 81" stroke="#849d8f" stroke-width="3"/>
</g>
</svg>
"""

benign_visual = """
<svg viewBox="0 0 250 115" width="100%" xmlns="http://www.w3.org/2000/svg">
<rect width="250" height="115" rx="10" fill="#151d1b"/>
<path d="M45 18 C25 2 7 19 20 36 L20 77 C7 94 25 111 45 95 L145 95 C165 111 183 94 170 77 L170 36 C183 19 165 2 145 18 Z"
fill="#c8d7cf" stroke="#82b49a" stroke-width="2"/>
<ellipse cx="108" cy="57" rx="17" ry="23" fill="#c7ad75" opacity=".9"/>
<ellipse cx="108" cy="57" rx="11" ry="16" fill="#d5c398"/>
</svg>
"""

malignant_visual = """
<svg viewBox="0 0 250 115" width="100%" xmlns="http://www.w3.org/2000/svg">
<rect width="250" height="115" rx="10" fill="#151d1b"/>
<path d="M45 18 C25 2 7 19 20 36 L20 77 C7 94 25 111 45 95 L145 95 C165 111 183 94 170 77 L170 36 C183 19 165 2 145 18 Z"
fill="#c8d7cf" stroke="#82b49a" stroke-width="2"/>
<path d="M100 35 L119 22 L127 43 L144 47 L128 63 L139 81 L114 75 L99 90 L92 68 L76 58 L93 47 Z"
fill="#b86c70" stroke="#d28b83" stroke-width="2"/>
</svg>
"""

# =========================================================
# MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "osteoxai_best.keras was not found in the repository root."
        )
    return tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )


def prepare_image(pil_image):
    image = pil_image.convert("RGB")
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
        and "efficientnet" in (
            layer.name + layer.__class__.__name__
        ).lower()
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
        raise ValueError("Unable to access Grad-CAM features.")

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
        np.clip(
            0.62 * base + 0.38 * colored,
            0, 255
        )
    )

    return Image.fromarray(overlay)


# =========================================================
# HEADER
# =========================================================

header1, header2 = st.columns([2, 1])

with header1:
    st.markdown("""
    <div class="brand">OSTEO<span>XAI</span></div>
    <div class="brand-sub">BONE TUMOR CLASSIFICATION</div>
    """, unsafe_allow_html=True)

with header2:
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

    left, right = st.columns([1.3, 0.9], gap="large")

    with left:
        st.markdown("""
        <div class="hero">
            <div class="eyebrow">AI-POWERED BONE IMAGING RESEARCH</div>
            <h1>See Beyond<br>the <span>Image.</span></h1>
            <h3>Explainable Bone Tumor Classification</h3>
            <p>
            An explainable deep learning research platform
            designed to classify bone X-ray images into
            Normal, Benign and Malignant categories.
            Explore AI-assisted image analysis and
            visual explanations through Grad-CAM.
            </p>
            <div class="section-label">
            NORMAL &nbsp; | &nbsp; BENIGN &nbsp; | &nbsp; MALIGNANT
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown(
            f'<div class="hero-visual">{bone_illustration}</div>',
            unsafe_allow_html=True
        )

    st.write("")

    if st.button("Start X-ray Analysis →"):
        st.session_state["navigate_analysis"] = True
        st.rerun()

    st.markdown("---")

    # CLASSIFICATION

    st.markdown("## Three-Class Classification")
    st.caption(
        "Three bone X-ray image categories recognized by the model."
    )

    cols = st.columns(3)

    class_data = [
        ("Normal", "Healthy bone appearance without the classified lesion pattern.",
         "CLASS 01", normal_visual, "normal"),
        ("Benign", "Non-malignant bone lesion category.",
         "CLASS 02", benign_visual, "benign"),
        ("Malignant", "Malignant bone lesion category.",
         "CLASS 03", malignant_visual, "malignant")
    ]

    for col, item in zip(cols, class_data):

        name, description, number, visual, css = item

        with col:
            st.markdown(f"""
            <div class="class-card {css}">
                {visual}
                <h3>{name}</h3>
                <p>{description}</p>
                <div class="class-number">{number}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.markdown("---")

    # WORKFLOW

    st.markdown("## Analysis Workflow")
    st.caption("From X-ray input to explainable model output.")

    workflow = [
        ("01 / INPUT", "X-ray Upload",
         "Upload a bone X-ray image."),
        ("02 / PROCESS", "AI Analysis",
         "EfficientNetB0-based image processing."),
        ("03 / EXPLAIN", "Visual Explanation",
         "Generate Grad-CAM heatmaps."),
        ("04 / OUTPUT", "Classification",
         "Explore the three model classes.")
    ]

    cols = st.columns(4)

    for col, item in zip(cols, workflow):
        with col:
            st.markdown(f"""
            <div class="info-card">
                <div class="step-number">{item[0]}</div>
                <h3>{item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.markdown("---")

    st.markdown("## Model Overview")

    cols = st.columns(3)

    overview = [
        ("Architecture", "EfficientNetB0"),
        ("Learning", "Transfer Learning + Fine-Tuning"),
        ("Explainability", "Grad-CAM")
    ]

    for col, (heading, value) in zip(cols, overview):
        with col:
            st.markdown(f"""
            <div class="info-card">
                <div class="section-label">{heading}</div>
                <h3>{value}</h3>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class="footer">
    OSTEOXAI &nbsp; • &nbsp; BONE TUMOR IMAGING RESEARCH
    <br><br>
    Academic research prototype | Not for clinical diagnosis
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# ANALYSIS PAGE
# =========================================================

elif page == "Analyze X-ray" or st.session_state.pop(
    "navigate_analysis", False
):

    st.markdown("## Analyze Your X-ray")
    st.caption(
        "Upload a JPEG or PNG bone X-ray for model-based classification."
    )

    uploaded = st.file_uploader(
        "Upload bone X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:

            pil_image = Image.open(uploaded).convert("RGB")

            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("### Uploaded X-ray")
                st.image(
                    pil_image,
                    use_container_width=True
                )

            with st.spinner("Running EfficientNetB0 analysis..."):

                input_tensor = prepare_image(pil_image)
                model = load_model()

                scores = model.predict(
                    input_tensor, verbose=0
                )[0]

                predicted_index = int(np.argmax(scores))
                predicted_class = CLASS_NAMES[predicted_index]

                heatmap = make_gradcam(
                    model,
                    input_tensor,
                    predicted_index
                )

                overlay = overlay_heatmap(
                    input_tensor,
                    heatmap
                )

            with col2:
                st.markdown("### Grad-CAM Visualization")
                st.image(
                    overlay,
                    use_container_width=True
                )

            st.markdown("---")

            st.markdown("## Classification Result")

            st.markdown(f"""
            <div class="result-card">
                <div class="section-label">MODEL PREDICTION</div>
                <h1>{predicted_class}</h1>
                <p>
                Highest-scoring category identified by
                the three-class classification model.
                </p>
            </div>
            """, unsafe_allow_html=True)

            max_score = float(scores[predicted_index])

            if max_score < LOW_SCORE_THRESHOLD:
                st.warning(
                    f"Low model score: {max_score:.1%}. "
                    "The prediction should be interpreted cautiously."
                )
            else:
                st.info(
                    f"Highest model score: {max_score:.1%}. "
                    "This is not a calibrated diagnostic probability."
                )

            st.markdown("### Class-wise Scores")

            for name, score in zip(CLASS_NAMES, scores):
                st.write(f"**{name} — {float(score):.2%}**")
                st.progress(
                    float(np.clip(score, 0, 1))
                )

            st.markdown("---")

            with st.expander("Understanding the Grad-CAM output"):
                st.write("""
                Grad-CAM highlights image regions that
                contribute to the selected model class score.

                It provides a visual explanation of model
                behaviour and does not establish the presence
                or location of a clinically confirmed tumour.
                """)

        except Exception as exc:
            st.error(f"Image analysis failed: {exc}")

    else:
        st.markdown("""
        <div class="visual-panel">
            <div class="section-label">IMAGE ANALYSIS WORKSPACE</div>
            <h3>Ready for X-ray input</h3>
            <p>
            Upload an image to begin classification,
            explore class-wise model scores and view
            its Grad-CAM visualization.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    <div class="visual-panel">
        <div class="section-label">RESEARCH PROJECT</div>
        <h2>Explainable Bone Tumor Classification</h2>
        <p>
        OsteoXAI is a three-class bone X-ray image
        classification research prototype developed
        using deep learning and explainable AI.
        </p>
        <p>
        The model uses ImageNet-pretrained EfficientNetB0
        with transfer learning and fine-tuning to
        classify images into Normal, Benign and
        Malignant categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Key Components")

    st.markdown("""
    - **Image classification:** Three-class bone X-ray analysis.
    - **Deep learning:** EfficientNetB0 architecture.
    - **Explainability:** Grad-CAM visual interpretation.
    - **Image processing:** RGB conversion and 224 × 224 resizing.
    """)

    st.markdown("---")

    st.markdown("""
    <div class="footer">
    DISCLAIMER
    <br><br>
    OsteoXAI is an academic research prototype intended
    solely for educational and research purposes.
    It is not a medical device and must not be used
    for clinical diagnosis or treatment decisions.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# GLOBAL FOOTER
# =========================================================

if page != "Home":
    st.markdown("---")
    st.markdown("""
    <div class="footer">
    OSTEOXAI | BONE TUMOR CLASSIFICATION RESEARCH
    <br>
    Academic & Research Purposes Only
    </div>
    """, unsafe_allow_html=True)

