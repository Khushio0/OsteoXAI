
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import os

# ============================================================
# OSTEOXAI | BONE TUMOR CLASSIFICATION
# ============================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Intelligence",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"

MODEL_PATHS = [
    ROOT / "osteoxai_best.keras",
    ROOT / "model" / "osteoxai_best.keras",
    ROOT / "models" / "osteoxai_best.keras"
]

CLASSES = ["Normal", "Benign", "Malignant"]

COLORS = {
    "Normal": "#77BFA3",
    "Benign": "#D6B879",
    "Malignant": "#D77E88"
}

# ============================================================
# THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101513;
    --panel: #191F1D;
    --panel2: #202825;
    --green: #85BFA4;
    --white: #E9EFEB;
    --muted: #A1AAA5;
    --border: #35443D;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--white) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(16,21,19,0.95);
}

[data-testid="stMain"] {
    background:
      radial-gradient(ellipse at 85% 5%, rgba(75,125,98,.12), transparent 35%),
      #101513;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: #E9EFEB !important;
}

p, li, label {
    color: #B7C1BA;
}

hr {
    border-color: #344039;
    margin: 35px 0;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #F1F5F2;
}

.brand span {
    color: #85BFA4;
}

.brand-sub {
    font-size: 10px;
    letter-spacing: 3px;
    color: #91A69A;
    font-weight: 700;
    margin-top: 3px;
}

.eyebrow {
    color: #85BFA4;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(38px, 5vw, 62px);
    line-height: 1.13;
    font-weight: 800;
    letter-spacing: -2.5px;
    color: #EEF2EF;
}

.hero-title span {
    color: #85BFA4;
}

.hero-description {
    color: #AEBAB2;
    font-size: 16px;
    line-height: 1.9;
    max-width: 650px;
}

.panel {
    background: linear-gradient(145deg, #202925, #171D1A);
    border: 1px solid #39483F;
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 15px;
}

.class-panel {
    background: #1A211E;
    border: 1px solid #3B4941;
    border-radius: 15px;
    overflow: hidden;
    min-height: 340px;
}

.class-top {
    height: 4px;
    width: 100%;
}

.class-body {
    padding: 18px;
}

.class-title {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: #EEF2EF;
    margin-top: 13px;
}

.class-description {
    font-size: 13px;
    color: #AEB8B1;
    line-height: 1.7;
    min-height: 44px;
}

.small-label {
    color: #85BFA4;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}

.metric-card {
    background: #1C2420;
    border: 1px solid #38483E;
    border-radius: 13px;
    padding: 18px;
    text-align: center;
}

.metric-value {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    color: #85BFA4;
}

.metric-label {
    font-size: 11px;
    letter-spacing: 1px;
    color: #AEB8B1;
}

.stButton > button {
    background: #83B99C !important;
    color: #101713 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 12px 23px !important;
    font-weight: 700 !important;
}

.stButton > button:hover {
    background: #A0D0B5 !important;
}

[data-testid="stFileUploader"] {
    background: #1B2420;
    border: 1px dashed #658B76;
    border-radius: 12px;
    padding: 14px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small {
    color: #D4DED7 !important;
}

[data-testid="stTabs"] button {
    color: #AAB7AE;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #8FC6A7 !important;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    for path in MODEL_PATHS:
        if path.exists():
            return tf.keras.models.load_model(
                str(path),
                compile=False
            )
    return None


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):
    image = image.convert("RGB")

    image_array = tf.keras.utils.img_to_array(image)

    image_array = tf.image.resize_with_pad(
        image_array,
        224,
        224
    )

    image_array = tf.expand_dims(image_array, axis=0)

    # Keep 0-255 input range used by the trained model.
    return image_array


# ============================================================
# GRAD-CAM
# ============================================================

def generate_gradcam(model, image_tensor, class_index):
    try:
        target_layer = None

        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                target_layer = layer
                break

        if target_layer is None:
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.Model):
                    for sublayer in reversed(layer.layers):
                        if isinstance(sublayer, tf.keras.layers.Conv2D):
                            target_layer = sublayer
                            break
                if target_layer is not None:
                    break

        if target_layer is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(
                image_tensor,
                training=False
            )
            loss = predictions[:, class_index]

        gradients = tape.gradient(loss, conv_outputs)

        if gradients is None:
            return None

        weights = tf.reduce_mean(
            gradients,
            axis=(0, 1, 2)
        )

        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(
            conv_outputs * weights,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()

    except Exception:
        return None


def display_gradcam(image, heatmap):
    image_array = np.array(image.resize((224, 224)))

    if heatmap is None:
        st.info(
            "Grad-CAM could not be generated for this model configuration. "
            "The prediction is still available."
        )
        return

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (224, 224)
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.imshow(image_array)
    ax.imshow(heatmap, cmap="jet", alpha=0.42)
    ax.axis("off")

    fig.patch.set_facecolor("#191F1D")
    ax.set_facecolor("#191F1D")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ============================================================
# NAVIGATION
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

header_left, header_right = st.columns([2, 1])

with header_left:
    st.markdown("""
    <div class="brand">OSTEO<span>XAI</span></div>
    <div class="brand-sub">BONE TUMOR CLASSIFICATION INTELLIGENCE</div>
    """, unsafe_allow_html=True)

with header_right:
    nav1, nav2, nav3 = st.columns(3)

    if nav1.button("Home", use_container_width=True):
        st.session_state.page = "Home"

    if nav2.button("Analyze X-ray", use_container_width=True):
        st.session_state.page = "Analyze"

    if nav3.button("About", use_container_width=True):
        st.session_state.page = "About"

st.markdown("<hr>", unsafe_allow_html=True)


# ============================================================
# HOME PAGE
# ============================================================

if st.session_state.page == "Home":

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown("""
        <div style="padding-top:35px;">
            <div class="eyebrow">AI-POWERED MEDICAL IMAGE RESEARCH</div>
            <br>
            <div class="hero-title">
                See Beyond<br>
                the <span>Image.</span>
            </div>
            <br>
            <div class="hero-description">
                An explainable deep learning research prototype
                focused on three-class bone tumor classification.
                Explore Normal, Benign and Malignant bone X-ray
                categories through AI-based predictions and
                visual explanations.
            </div>
            <br>
            <div class="small-label">
                EFFICIENTNETB0 &nbsp; | &nbsp;
                TRANSFER LEARNING &nbsp; | &nbsp; GRAD-CAM
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        if st.button("Explore X-ray Analysis →"):
            st.session_state.page = "Analyze"
            st.rerun()

    with right:
        st.markdown("""
        <div class="panel" style="text-align:center;padding:15px;">
            <div class="eyebrow">RADIOGRAPHIC INTELLIGENCE</div>
        </div>
        """, unsafe_allow_html=True)

        hero_path = ASSETS / "hero_xray.jpg"

        if hero_path.exists():
            st.image(
                str(hero_path),
                use_container_width=True
            )
        else:
            st.markdown("""
            <div class="panel" style="
                min-height:330px;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                background:radial-gradient(
                    circle at center,
                    #354B40,
                    #171E1B 75%
                );">
                <div>
                    <div style="
                        font-size:65px;
                        color:#B6D3C0;
                        font-weight:300;">
                        ◈
                    </div>
                    <div class="eyebrow">
                        BONE IMAGING INTELLIGENCE
                    </div>
                    <p style="font-size:12px;">
                        Deep Learning · Medical Imaging · Explainable AI
                    </p>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("## Three-Class Classification")
    st.caption(
        "Explore the three bone X-ray categories recognized by the model."
    )

    descriptions = {
        "Normal": "Healthy bone appearance without the classified lesion pattern.",
        "Benign": "A non-malignant bone lesion category.",
        "Malignant": "A malignant bone lesion category."
    }

    for i in range(0, 3):
        pass

    cols = st.columns(3, gap="medium")

    for col, name in zip(cols, CLASSES):
        with col:
            st.markdown(
                f'<div class="class-panel">'
                f'<div class="class-top" style="background:{COLORS[name]}"></div>'
                f'<div class="class-body">'
                f'<div class="small-label">BONE X-RAY CATEGORY</div>'
                f'<div class="class-title">{name}</div>'
                f'<div class="class-description">{descriptions[name]}</div>'
                f'<div class="small-label">CLASS {CLASSES.index(name)+1:02d}</div>'
                f'</div></div>',
                unsafe_allow_html=True
            )

            # Actual reference radiographs, not generated illustrations.
            image_extensions = [".jpg", ".jpeg", ".png", ".webp"]
            image_file = None

            for ext in image_extensions:
                candidate = ASSETS / "classes" / f"{name.lower()}{ext}"
                if candidate.exists():
                    image_file = candidate
                    break

            if image_file:
                st.image(
                    str(image_file),
                    caption=f"{name} bone X-ray reference image",
                    use_container_width=True
                )
            else:
                st.info(
                    f"Add the actual {name} X-ray image to "
                    f"assets/classes/{name.lower()}.jpg"
                )

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("## Analysis Workflow")
    st.caption("From radiographic input to explainable model output.")

    steps = [
        ("01 / INPUT", "X-ray Upload",
         "Upload a bone X-ray image for analysis."),
        ("02 / PROCESS", "AI Analysis",
         "EfficientNetB0-based image processing."),
        ("03 / EXPLAIN", "Grad-CAM",
         "Visualize influential image regions."),
        ("04 / OUTPUT", "Classification",
         "Explore three-class prediction scores.")
    ]

    step_cols = st.columns(4)

    for col, (number, title, description) in zip(step_cols, steps):
        with col:
            st.markdown(f"""
            <div class="panel" style="min-height:175px;">
                <div class="small-label">{number}</div>
                <h3 style="font-size:19px;margin-top:20px;">
                    {title}
                </h3>
                <p style="font-size:12px;line-height:1.7;">
                    {description}
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="panel" style="text-align:center;margin-top:20px;">
        <div class="eyebrow">RESEARCH PROTOTYPE</div>
        <h3>Intelligent Bone Tumor Classification</h3>
        <p>
            Image-based classification · Transfer learning ·
            Explainable artificial intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# ANALYSIS PAGE
# ============================================================

elif st.session_state.page == "Analyze":

    st.markdown("## Analyze Your X-ray")
    st.caption(
        "Upload a JPEG or PNG bone X-ray to explore model predictions "
        "and visual explanations."
    )

    model = load_model()

    if model is None:
        st.error(
            "Model file not found. Add osteoxai_best.keras "
            "to the repository root or models folder."
        )

    uploaded_file = st.file_uploader(
        "Upload bone X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Image Preview")

        left, right = st.columns([1, 1])

        with left:
            st.image(
                image,
                caption="Uploaded bone X-ray",
                use_container_width=True
            )

        with right:
            st.markdown("""
            <div class="panel">
                <div class="eyebrow">IMAGE INFORMATION</div>
                <h3>Radiographic Input</h3>
                <p>Image format: RGB</p>
                <p>Model input: 224 × 224 pixels</p>
                <p>Architecture: EfficientNetB0</p>
                <p>Classification: Three classes</p>
            </div>
            """, unsafe_allow_html=True)

        if st.button("Run Classification", use_container_width=True):

            if model is None:
                st.error("The trained model could not be loaded.")
            else:
                with st.spinner("Analyzing X-ray image..."):

                    try:
                        input_tensor = preprocess_image(image)

                        predictions = model.predict(
                            input_tensor,
                            verbose=0
                        )

                        probabilities = np.array(
                            predictions[0]
                        ).astype(float)

                        # Softmax fallback if outputs are logits.
                        if (
                            np.any(probabilities < 0)
                            or not np.isclose(probabilities.sum(), 1.0, atol=0.01)
                        ):
                            exp_values = np.exp(
                                probabilities - np.max(probabilities)
                            )
                            probabilities = exp_values / exp_values.sum()

                        predicted_index = int(
                            np.argmax(probabilities)
                        )

                        predicted_class = CLASSES[predicted_index]

                        st.session_state.result = {
                            "class": predicted_class,
                            "probabilities": probabilities,
                            "image": image,
                            "input_tensor": input_tensor,
                            "index": predicted_index
                        }

                    except Exception as error:
                        st.error(f"Prediction error: {error}")

        if "result" in st.session_state:

            result = st.session_state.result

            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("## Classification Results")

            result_class = result["class"]
            confidence = float(
                result["probabilities"][result["index"]] * 100
            )

            st.markdown(
                f"""
                <div class="panel">
                    <div class="eyebrow">MODEL PREDICTION</div>
                    <h1 style="
                        font-size:38px;
                        color:{COLORS[result_class]} !important;">
                        {result_class}
                    </h1>
                    <p>Model confidence: {confidence:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("### Class Probability Distribution")

            chart_data = {
                "Class": CLASSES,
                "Probability (%)": [
                    float(x * 100)
                    for x in result["probabilities"]
                ]
            }

            st.bar_chart(
                chart_data,
                x="Class",
                y="Probability (%)",
                color="#85BFA4"
            )

            st.markdown("### Prediction Breakdown")

            metric_cols = st.columns(3)

            for col, name, probability in zip(
                metric_cols,
                CLASSES,
                result["probabilities"]
            ):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{name.upper()}</div>
                        <div class="metric-value">
                            {probability*100:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<hr>", unsafe_allow_html=True)

            st.markdown("## Visual Explanation | Grad-CAM")

            st.caption(
                "The heatmap highlights image regions that influence "
                "the model prediction. It is an explanation of model "
                "behavior, not a confirmed tumor boundary."
            )

            heatmap = generate_gradcam(
                model,
                result["input_tensor"],
                result["index"]
            )

            display_gradcam(
                result["image"],
                heatmap
            )

            st.warning(
                "Research prototype only. Predictions are not "
                "medical diagnoses and must not replace evaluation "
                "by a qualified radiologist or clinician."
            )


# ============================================================
# ABOUT PAGE
# ============================================================

elif st.session_state.page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    <div class="panel">
        <div class="eyebrow">PROJECT OVERVIEW</div>
        <h2>Explainable Bone Tumor Classification</h2>
        <p style="line-height:1.9;">
            OsteoXAI is an academic deep learning research prototype
            developed to investigate automated classification of
            bone X-ray images into Normal, Benign and Malignant
            categories.
        </p>
        <p style="line-height:1.9;">
            The system uses transfer learning with EfficientNetB0
            and incorporates Grad-CAM-based visual explanations
            to explore the image regions influencing model predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Architecture")

    model_cols = st.columns(3)

    model_info = [
        ("01", "EfficientNetB0", "Image feature extraction"),
        ("02", "Transfer Learning", "Fine-tuned deep learning"),
        ("03", "Grad-CAM", "Visual model explainability")
    ]

    for col, (number, title, desc) in zip(model_cols, model_info):
        with col:
            st.markdown(f"""
            <div class="panel">
                <div class="small-label">{number}</div>
                <h3>{title}</h3>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### Classification Categories")

    for name in CLASSES:
        st.markdown(
            f"**{name}:** {descriptions[name] if 'descriptions' in globals() else ''}"
        )

    st.info(
        "OsteoXAI is intended for academic research and demonstration. "
        "It is not a clinically validated diagnostic system."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;padding:15px 0;">
    <div class="brand" style="font-size:21px;">
        OSTEO<span>XAI</span>
    </div>
    <div class="brand-sub">
        BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>
    <p style="font-size:11px;margin-top:18px;">
        Academic Research Prototype · Explainable Deep Learning ·
        Medical Image Analysis
    </p>
    <p style="font-size:10px;color:#77847C;">
        Not intended for clinical diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)
