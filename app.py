
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Classification",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CLASS_ASSETS = ASSETS / "classes"
MODEL_PATH = ROOT / "osteoxai_best.keras"

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224

# =========================================================
# THEME: GRAPHITE / CHARCOAL / GREEN
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #111416;
    color: #F1F4F2;
}

[data-testid="stHeader"] {
    background: rgba(17,20,22,0.95);
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 90% 5%,
        rgba(100,155,125,0.10), transparent 35%),
        #111416;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F1F4F2 !important;
    font-weight: 650 !important;
}

p, label, li {
    color: #B8C1BE;
}

.eyebrow {
    color: #88BCA2;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    font-size: clamp(42px, 5vw, 68px);
    font-weight: 800;
    line-height: 1.08;
    color: #F3F5F3;
    letter-spacing: -2px;
}

.hero-accent {
    color: #8CC5A5;
}

.hero-description {
    color: #BAC3BF;
    font-size: 17px;
    line-height: 1.8;
    max-width: 680px;
}

.panel {
    background: #1B2022;
    border: 1px solid #343F3C;
    border-radius: 15px;
    padding: 23px;
    margin-bottom: 12px;
}

.metric-card {
    background: #1C2223;
    border: 1px solid #394641;
    border-radius: 13px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #8EAAA0;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}

.metric-value {
    color: #F0F4F1;
    font-size: 24px;
    font-weight: 750;
    margin-top: 9px;
}

.class-normal {
    border-top: 4px solid #83BDA0;
}

.class-benign {
    border-top: 4px solid #D1B77A;
}

.class-malignant {
    border-top: 4px solid #C77C85;
}

.stButton > button {
    background: #85B99B;
    color: #111916;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 11px 24px;
}

.stButton > button:hover {
    background: #A2D0B4;
    color: #111916;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #1B2022;
    border: 1px dashed #638775;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stTabs"] button {
    color: #C4D0C9;
}

[data-testid="stImage"] img {
    border-radius: 10px;
}

hr {
    border-color: #343D3A;
    margin-top: 35px;
    margin-bottom: 35px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# =========================================================
# IMAGE ASSET LOADING
# =========================================================

def find_asset(folder, name):
    extensions = [".jpg", ".jpeg", ".png", ".webp"]

    for ext in extensions:
        path = folder / f"{name}{ext}"
        if path.exists():
            return path

    return None


def show_class_image(name):
    path = find_asset(CLASS_ASSETS, name.lower())

    if path:
        st.image(str(path), use_container_width=True)
    else:
        st.info(
            f"Image asset missing: assets/classes/{name.lower()}.jpg"
        )


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):
    image = image.convert("RGB")

    array = np.array(image).astype("float32")

    resized = tf.image.resize_with_pad(
        array,
        IMAGE_SIZE,
        IMAGE_SIZE
    ).numpy()

    return np.expand_dims(resized, axis=0)


# =========================================================
# GRAD-CAM
# =========================================================

def find_last_conv(layer):
    """Find the last convolutional layer, including nested models."""

    for sublayer in reversed(layer.layers):
        if isinstance(sublayer, tf.keras.Model):
            found = find_last_conv(sublayer)
            if found is not None:
                return found

        if isinstance(sublayer, tf.keras.layers.Conv2D):
            return sublayer

    return None


def generate_gradcam(model, image_array, class_index):
    try:
        conv_layer = find_last_conv(model)

        if conv_layer is None:
            return None

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(
                image_array,
                training=False
            )

            score = predictions[:, class_index]

        gradients = tape.gradient(score, conv_outputs)

        if gradients is None:
            return None

        weights = tf.reduce_mean(
            gradients,
            axis=(1, 2)
        )

        feature_maps = conv_outputs[0]
        weights = weights[0]

        heatmap = tf.reduce_sum(
            feature_maps * weights[tf.newaxis, tf.newaxis, :],
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)
        heatmap = heatmap / (
            tf.reduce_max(heatmap) + 1e-8
        )

        heatmap = heatmap.numpy()

        heatmap = cv2.resize(
            heatmap,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        heatmap = np.uint8(255 * heatmap)

        colored = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        colored = cv2.cvtColor(
            colored,
            cv2.COLOR_BGR2RGB
        )

        original = image_array[0].astype(np.uint8)

        overlay = cv2.addWeighted(
            original,
            0.60,
            colored,
            0.40,
            0
        )

        return overlay

    except Exception as error:
        st.warning(f"Grad-CAM could not be generated: {error}")
        return None


# =========================================================
# HEADER
# =========================================================

header_left, header_right = st.columns([1.5, 1])

with header_left:
    st.markdown(
        "# OSTEO<span style='color:#8CC5A5'>XAI</span>",
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="eyebrow">BONE TUMOR CLASSIFICATION INTELLIGENCE</p>',
        unsafe_allow_html=True
    )

with header_right:
    page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        st.markdown(
            '<p class="eyebrow">AI-POWERED MEDICAL IMAGE RESEARCH</p>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="hero-title">See Beyond<br>the '
            '<span class="hero-accent">Image.</span></div>',
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown("""
        <div class="hero-description">
        An explainable deep learning research prototype focused
        on three-class bone tumor classification.

        Explore Normal, Benign and Malignant bone X-ray
        categories through image-based predictions and
        Grad-CAM visual explanations.
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown(
            '<p class="eyebrow">EFFICIENTNETB0 &nbsp; | &nbsp; '
            'TRANSFER LEARNING &nbsp; | &nbsp; GRAD-CAM</p>',
            unsafe_allow_html=True
        )

        st.write("")

        if st.button("Explore X-ray Analysis →"):
            st.session_state["navigate_analysis"] = True
            st.rerun()

    with right:

        hero_image = find_asset(ASSETS, "hero_xray")

        st.markdown(
            '<p class="eyebrow">RADIOGRAPHIC INTELLIGENCE</p>',
            unsafe_allow_html=True
        )

        if hero_image:
            st.image(str(hero_image), use_container_width=True)
        else:
            st.info(
                "Add a radiographic image at "
                "assets/hero_xray.jpg"
            )

    st.divider()

    st.markdown("## Three-Class Classification")

    st.caption(
        "Explore the three bone X-ray categories recognized by the model."
    )

    columns = st.columns(3, gap="medium")

    class_details = [
        {
            "name": "Normal",
            "description": "Radiographs without the classified bone tumour pattern.",
            "style": "class-normal"
        },
        {
            "name": "Benign",
            "description": "Radiographs showing non-malignant bone lesions.",
            "style": "class-benign"
        },
        {
            "name": "Malignant",
            "description": "Radiographs showing malignant bone lesions.",
            "style": "class-malignant"
        }
    ]

    for col, item in zip(columns, class_details):

        with col:

            st.markdown(
                f'<div class="panel {item["style"]}">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<p class="eyebrow">BONE X-RAY CATEGORY</p>',
                unsafe_allow_html=True
            )

            st.markdown(f"### {item['name']}")
            st.write(item["description"])

            st.markdown("</div>", unsafe_allow_html=True)

            show_class_image(item["name"])

    st.divider()

    st.markdown("## Analysis Workflow")

    workflow = st.columns(4)

    workflow_items = [
        ("01 / INPUT", "X-ray Upload",
         "Upload a bone radiograph."),
        ("02 / PROCESS", "AI Analysis",
         "EfficientNetB0 image processing."),
        ("03 / EXPLAIN", "Grad-CAM",
         "Visualize influential image regions."),
        ("04 / OUTPUT", "Classification",
         "Explore three-class prediction scores.")
    ]

    for col, item in zip(workflow, workflow_items):
        with col:
            with st.container(border=True):
                st.markdown(
                    f'<p class="eyebrow">{item[0]}</p>',
                    unsafe_allow_html=True
                )
                st.markdown(f"### {item[1]}")
                st.write(item[2])


# =========================================================
# ANALYSIS PAGE
# =========================================================

elif page == "Analyze X-ray":

    st.markdown("## Analyze Your Bone X-ray")

    st.caption(
        "Upload a JPEG or PNG radiograph to explore model predictions "
        "and visual explanations."
    )

    uploaded_file = st.file_uploader(
        "Upload bone X-ray image",
        type=["jpg", "jpeg", "png"],
        key="bone_upload"
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.divider()

        original_col, details_col = st.columns(
            [1, 1],
            gap="large"
        )

        with original_col:
            st.markdown("### Uploaded Radiograph")
            st.image(image, use_container_width=True)

        with details_col:

            st.markdown("### Image Information")

            st.write(f"Filename: {uploaded_file.name}")
            st.write(f"Image dimensions: {image.size[0]} × {image.size[1]}")
            st.write("Input format: RGB")
            st.write("Model input: 224 × 224")

        st.divider()

        if st.button("Run Classification", type="primary"):

            with st.spinner("Analyzing bone X-ray..."):

                model = load_model()

                if model is None:
                    st.error(
                        "Model not found. Place "
                        "osteoxai_best.keras in the repository root."
                    )
                    st.stop()

                image_array = preprocess_image(image)

                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                probabilities = np.asarray(predictions)[0]

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = CLASS_NAMES[predicted_index]

                confidence = float(
                    probabilities[predicted_index]
                ) * 100

                st.session_state["prediction"] = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "probabilities": probabilities.tolist(),
                    "image": image_array
                }

        if "prediction" in st.session_state:

            result = st.session_state["prediction"]

            st.divider()

            st.markdown("## Classification Results")

            result_col, confidence_col = st.columns(2)

            with result_col:
                st.markdown(
                    '<p class="eyebrow">PREDICTED CATEGORY</p>',
                    unsafe_allow_html=True
                )
                st.markdown(f"# {result['class']}")

            with confidence_col:
                st.markdown(
                    '<p class="eyebrow">MODEL CONFIDENCE</p>',
                    unsafe_allow_html=True
                )
                st.markdown(
                    f"# {result['confidence']:.2f}%"
                )

            st.divider()

            st.markdown("### Class Probability Distribution")

            for name, probability in zip(
                CLASS_NAMES,
                result["probabilities"]
            ):
                st.write(
                    f"**{name}** — {probability * 100:.2f}%"
                )
                st.progress(
                    float(np.clip(probability, 0, 1))
                )

            st.divider()

            st.markdown("## Grad-CAM Visualization")

            st.caption(
                "Gradient-weighted Class Activation Mapping "
                "highlights image regions influencing the prediction."
            )

            model = load_model()

            overlay = generate_gradcam(
                model,
                np.array(result["image"]),
                CLASS_NAMES.index(result["class"])
            )

            if overlay is not None:

                cam_col1, cam_col2 = st.columns(2)

                with cam_col1:
                    st.markdown("### Original Input")
                    st.image(
                        result["image"][0].astype(np.uint8),
                        use_container_width=True
                    )

                with cam_col2:
                    st.markdown("### Grad-CAM Heatmap")
                    st.image(
                        overlay,
                        use_container_width=True
                    )

            else:
                st.warning(
                    "Grad-CAM visualization is unavailable "
                    "for this model configuration."
                )

            st.caption(
                "Research prototype only. Predictions are not "
                "a clinical diagnosis."
            )

    else:
        st.info(
            "Upload a bone X-ray image to begin the analysis workflow."
        )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    OsteoXAI is an explainable deep learning research prototype
    developed for three-class bone X-ray image classification.

    The system explores the classification of radiographic images
    into Normal, Benign and Malignant categories.
    """)

    st.divider()

    st.markdown("### Model Architecture")

    details = st.columns(3)

    with details[0]:
        st.markdown("**Architecture**")
        st.write("EfficientNetB0")

    with details[1]:
        st.markdown("**Learning**")
        st.write("Transfer Learning + Fine-Tuning")

    with details[2]:
        st.markdown("**Explainability**")
        st.write("Grad-CAM")

    st.divider()

    st.markdown("### Research Workflow")

    st.write("""
    1. Bone X-ray image input.
    2. Image preprocessing and resizing.
    3. EfficientNetB0-based classification.
    4. Three-class probability estimation.
    5. Grad-CAM-based visual explanation.
    """)

    st.divider()

    st.markdown("### Important Note")

    st.write("""
    OsteoXAI is an academic research prototype and is not
    intended to replace professional radiological assessment,
    clinical diagnosis or medical decision-making.
    """)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    '<p class="eyebrow" style="text-align:center;">'
    'OSTEOXAI | BONE TUMOR CLASSIFICATION RESEARCH'
    '</p>',
    unsafe_allow_html=True
)

st.caption(
    "Explainable AI · Medical Imaging · Deep Learning"
)

