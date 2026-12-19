import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import requests

from PIL import Image
from pathlib import Path


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="OsteoXAI | Bone Tumor Intelligence",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).parent

CLASSES = ["Normal", "Benign", "Malignant"]

COLORS = {
    "Normal": "#80B99C",
    "Benign": "#C9AC72",
    "Malignant": "#CF858B"
}

DESCRIPTIONS = {
    "Normal": "Radiographs without the classified bone tumour pattern.",
    "Benign": "Radiographs showing non-malignant bone lesions.",
    "Malignant": "Radiographs showing malignant bone lesions."
}

MODEL_CANDIDATES = [
    ROOT / "osteoxai_best.keras",
    ROOT / "models" / "osteoxai_best.keras",
    ROOT / "model" / "osteoxai_best.keras"
]


# =========================================================
# 2. ONLINE REFERENCE X-RAY IMAGE RETRIEVAL
# =========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_reference_samples():

    dataset_id = "MedOtter/" + "BT" + "XRD"

    samples = {
        "Normal": None,
        "Benign": None,
        "Malignant": None
    }

    api_url = "https://datasets-server.huggingface.co/rows"

    for offset in range(0, 3746, 100):

        try:
            response = requests.get(
                api_url,
                params={
                    "dataset": dataset_id,
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": 100
                },
                timeout=35
            )

            response.raise_for_status()

            rows = response.json().get("rows", [])

            if not rows:
                break

            for item in rows:

                row = item.get("row", {})
                image_data = row.get("image")

                if not isinstance(image_data, dict):
                    continue

                image_url = image_data.get("src")

                if not image_url:
                    continue

                tumor = int(row.get("tumor") or 0)
                benign = int(row.get("benign") or 0)
                malignant = int(row.get("malignant") or 0)

                if malignant == 1:
                    category = "Malignant"

                elif benign == 1:
                    category = "Benign"

                elif tumor == 0:
                    category = "Normal"

                else:
                    continue

                if samples[category] is None:

                    image_response = requests.get(
                        image_url,
                        timeout=30
                    )

                    image_response.raise_for_status()

                    samples[category] = image_response.content

            if all(value is not None for value in samples.values()):
                break

        except Exception:
            continue

    return samples


# =========================================================
# 3. THEME AND STYLING
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #111315;
    --surface: #191C1F;
    --surface2: #202427;
    --border: #343A3D;
    --green: #83B99C;
    --white: #F0F2F1;
    --muted: #A5ACAA;
}

html, body, [data-testid="stAppViewContainer"] {
    background: #111315 !important;
    color: var(--white) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stMain"] {
    background: #111315 !important;
}

[data-testid="stHeader"] {
    background: #111315 !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--white) !important;
    letter-spacing: -0.5px;
}

p, label, li {
    color: #B6BCB9;
}

hr {
    border-color: #343A3D;
    margin: 34px 0;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #F3F5F4;
}

.brand span {
    color: #83B99C;
}

.brand-sub {
    font-size: 9px;
    letter-spacing: 3px;
    color: #9BA6A0;
    font-weight: 700;
}

.eyebrow {
    color: #83B99C;
    font-size: 10px;
    letter-spacing: 3px;
    font-weight: 700;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(40px, 5vw, 65px);
    line-height: 1.12;
    letter-spacing: -2.5px;
    font-weight: 800;
    color: #F2F4F3;
}

.hero-title span {
    color: #83B99C;
}

.hero-text {
    color: #B4BCB8;
    font-size: 16px;
    line-height: 1.9;
}

.panel {
    background: #1A1E21;
    border: 1px solid #373E41;
    border-radius: 14px;
    padding: 22px;
}

.class-card {
    background: #1B1F22;
    border: 1px solid #3A4144;
    border-radius: 12px;
    padding: 18px;
    min-height: 145px;
}

.class-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: #F0F2F1;
}

.class-caption {
    font-size: 13px;
    line-height: 1.7;
    color: #AEB6B2;
}

.metric-card {
    background: #1B2022;
    border: 1px solid #394143;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

.stButton > button {
    background: #83B99C !important;
    color: #101714 !important;
    border: 1px solid #83B99C !important;
    border-radius: 7px !important;
    font-weight: 700 !important;
    min-height: 43px;
}

.stButton > button:hover {
    background: #A0CDB2 !important;
    border-color: #A0CDB2 !important;
}

.stButton > button p {
    color: #101714 !important;
}

[data-testid="stFileUploader"] {
    background: #1B2022;
    border: 1px dashed #64766B;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] label {
    color: #E6EBE8 !important;
}

[data-testid="stImage"] img {
    border-radius: 9px;
}

[data-testid="stTabs"] button {
    color: #B7BFBA;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: #83B99C !important;
}

[data-testid="stAlert"] {
    background: #202528;
    border-radius: 9px;
}

[data-testid="stMetric"] {
    background: #1B2022;
    border: 1px solid #394143;
    border-radius: 10px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: #83B99C !important;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():

    for path in MODEL_CANDIDATES:

        if path.exists():

            try:
                return tf.keras.models.load_model(
                    str(path),
                    compile=False
                )

            except Exception as error:
                st.error(f"Unable to load model: {error}")
                return None

    return None


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    array = tf.keras.utils.img_to_array(image)

    array = tf.image.resize_with_pad(
        array,
        224,
        224
    )

    # Keep pixel values in the 0–255 range,
    # matching the model's training preprocessing.

    return tf.expand_dims(array, axis=0)


# =========================================================
# 6. GRAD-CAM
# =========================================================

def generate_gradcam(model, image_tensor, class_index):

    try:

        # First, look for EfficientNet as a nested model.
        backbone = None
        backbone_index = None

        for index, layer in enumerate(model.layers):

            if isinstance(layer, tf.keras.Model):

                if "efficientnet" in layer.name.lower():

                    backbone = layer
                    backbone_index = index
                    break

        # Nested EfficientNet Grad-CAM.
        if backbone is not None:

            target_layer = None

            for layer in reversed(backbone.layers):

                if isinstance(layer, tf.keras.layers.Conv2D):
                    target_layer = layer
                    break

            if target_layer is None:
                return None

            feature_model = tf.keras.Model(
                inputs=backbone.inputs,
                outputs=[
                    target_layer.output,
                    backbone.output
                ]
            )

            with tf.GradientTape() as tape:

                conv_output, features = feature_model(
                    image_tensor,
                    training=False
                )

                x = features

                # Pass extracted features through the
                # remaining classification layers.
                for layer in model.layers[backbone_index + 1:]:

                    x = layer(x, training=False)

                predictions = x

                loss = predictions[:, class_index]

            gradients = tape.gradient(
                loss,
                conv_output
            )

        else:

            # Fallback for models where convolutional layers
            # are directly part of the main model.
            target_layer = None

            for layer in reversed(model.layers):

                if isinstance(layer, tf.keras.layers.Conv2D):
                    target_layer = layer
                    break

            if target_layer is None:
                return None

            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[
                    target_layer.output,
                    model.output
                ]
            )

            with tf.GradientTape() as tape:

                conv_output, predictions = grad_model(
                    image_tensor,
                    training=False
                )

                loss = predictions[:, class_index]

            gradients = tape.gradient(
                loss,
                conv_output
            )

        if gradients is None:
            return None

        weights = tf.reduce_mean(
            gradients,
            axis=(0, 1, 2)
        )

        conv_output = conv_output[0]

        heatmap = tf.reduce_sum(
            conv_output * weights,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        maximum = tf.reduce_max(heatmap)

        heatmap = heatmap / (maximum + 1e-8)

        return heatmap.numpy()

    except Exception as error:

        print("Grad-CAM error:", error)

        return None


def show_gradcam(image, heatmap):

    if heatmap is None:

        st.warning(
            "Grad-CAM could not be generated "
            "for this model configuration."
        )

        return

    original = np.array(
        image.resize((224, 224))
    )

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (224, 224)
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.imshow(original)

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.4
    )

    ax.axis("off")

    fig.patch.set_facecolor("#191C1F")
    ax.set_facecolor("#191C1F")

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# 7. NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "result" not in st.session_state:
    st.session_state.result = None


left, right = st.columns([2, 1])

with left:

    st.markdown(
        '<div class="brand">OSTEO<span>XAI</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">'
        'BONE TUMOR CLASSIFICATION INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

with right:

    pages = ["Home", "Analyze X-ray", "About"]

    selected_page = st.radio(
        "Navigation",
        pages,
        horizontal=True,
        label_visibility="collapsed",
        index=pages.index(st.session_state.page)
    )

    st.session_state.page = selected_page

st.markdown("<hr>", unsafe_allow_html=True)


# =========================================================
# 8. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    with st.spinner("Loading reference radiographs..."):
        reference_samples = get_reference_samples()

    hero_left, hero_right = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with hero_left:

        st.markdown(
            '<div class="eyebrow">'
            'AI-POWERED MEDICAL IMAGE RESEARCH'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="hero-title">
                See Beyond<br>
                the <span>Image.</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="hero-text">
                Harness deep learning to investigate bone tumour
                patterns across Normal, Benign and Malignant
                categories. OsteoXAI combines fine-tuned
                EfficientNetB0 classification with Grad-CAM
                visual explanations to explore image regions
                influencing model predictions.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.markdown(
            '<div class="eyebrow">'
            'EFFICIENTNETB0 &nbsp; | &nbsp; '
            'TRANSFER LEARNING &nbsp; | &nbsp; GRAD-CAM'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")

        if st.button("Explore X-ray Analysis →"):

            st.session_state.page = "Analyze X-ray"
            st.rerun()

    with hero_right:

        st.markdown(
            '<div class="eyebrow">'
            'RADIOGRAPHIC INTELLIGENCE'
            '</div>',
            unsafe_allow_html=True
        )

        hero_image = (
            reference_samples.get("Malignant")
            or reference_samples.get("Benign")
            or reference_samples.get("Normal")
        )

        if hero_image:

            st.image(
                hero_image,
                use_container_width=True,
                caption="Bone X-ray reference radiograph"
            )

        else:

            st.warning(
                "Reference radiographs are temporarily "
                "unavailable. Please refresh the application."
            )

    st.markdown("<hr>", unsafe_allow_html=True)

    # THREE-CLASS CLASSIFICATION

    st.header("Three-Class Classification")

    st.caption(
        "Three categories recognized by the OsteoXAI model."
    )

    cols = st.columns(3, gap="medium")

    for col, name in zip(cols, CLASSES):

        with col:

            with st.container(border=True):

                st.markdown(
                    '<div class="eyebrow">BONE X-RAY CATEGORY</div>',
                    unsafe_allow_html=True
                )

                st.subheader(name)

                st.write(DESCRIPTIONS[name])

                st.markdown(
                    f'<div style="height:3px;'
                    f'background:{COLORS[name]};'
                    f'border-radius:5px;"></div>',
                    unsafe_allow_html=True
                )

            image_data = reference_samples.get(name)

            if image_data:

                st.image(
                    image_data,
                    use_container_width=True,
                    caption=f"{name} reference radiograph"
                )

            else:

                st.warning(
                    f"{name} reference image unavailable."
                )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ANALYSIS WORKFLOW

    st.header("Analysis Workflow")

    st.caption(
        "From radiographic input to explainable model output."
    )

    workflow = [
        (
            "01 / INPUT",
            "X-ray Upload",
            "Upload a bone radiograph."
        ),
        (
            "02 / PROCESS",
            "AI Analysis",
            "EfficientNetB0 image processing."
        ),
        (
            "03 / EXPLAIN",
            "Grad-CAM",
            "Explore influential image regions."
        ),
        (
            "04 / OUTPUT",
            "Classification",
            "View three-class prediction scores."
        )
    ]

    cols = st.columns(4)

    for col, (number, title, description) in zip(
        cols,
        workflow
    ):

        with col:

            with st.container(border=True):

                st.markdown(
                    f'<div class="eyebrow">{number}</div>',
                    unsafe_allow_html=True
                )

                st.subheader(title)

                st.caption(description)

    st.markdown("<hr>", unsafe_allow_html=True)

    # RESEARCH PROTOTYPE

    st.subheader("Research Prototype")

    with st.container(border=True):

        st.markdown(
            '<div class="eyebrow">EXPLAINABLE DEEP LEARNING</div>',
            unsafe_allow_html=True
        )

        st.subheader("Explainable Bone Tumor Classification")

        st.write(
            "EfficientNetB0 · Transfer Learning · "
            "Three-Class Classification · Grad-CAM"
        )

        st.write(
            "An academic research implementation for exploring "
            "bone X-ray image classification and visual "
            "interpretability."
        )


# =========================================================
# 9. ANALYZE X-RAY PAGE
# =========================================================

elif st.session_state.page == "Analyze X-ray":

    st.header("Analyze Your X-ray")

    st.caption(
        "Upload a bone X-ray image to explore predictions "
        "and visual explanations."
    )

    model = load_model()

    if model is None:

        st.error(
            "Model not found. Place osteoxai_best.keras "
            "in the repository root or models folder."
        )

    uploaded = st.file_uploader(
        "Upload bone X-ray",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        try:

            image = Image.open(uploaded).convert("RGB")

            left, right = st.columns(2)

            with left:

                st.image(
                    image,
                    caption="Uploaded radiograph",
                    use_container_width=True
                )

            with right:

                st.subheader("Image Information")

                with st.container(border=True):

                    st.write("**Input resolution:** 224 × 224")
                    st.write("**Architecture:** EfficientNetB0")
                    st.write("**Learning:** Transfer Learning")
                    st.write("**Output:** Three Classes")

            if st.button(
                "Run Classification",
                use_container_width=True,
                disabled=(model is None)
            ):

                try:

                    with st.spinner("Analyzing radiograph..."):

                        tensor = preprocess_image(image)

                        output = model.predict(
                            tensor,
                            verbose=0
                        )[0]

                        probabilities = np.asarray(
                            output,
                            dtype=float
                        )

                        # Convert logits to probabilities if needed.
                        if (
                            np.any(probabilities < 0)
                            or not np.isclose(
                                probabilities.sum(),
                                1.0,
                                atol=0.01
                            )
                        ):

                            exp = np.exp(
                                probabilities - np.max(probabilities)
                            )

                            probabilities = exp / exp.sum()

                        index = int(np.argmax(probabilities))

                        st.session_state.result = {
                            "image": image,
                            "tensor": tensor,
                            "probabilities": probabilities,
                            "index": index,
                            "class": CLASSES[index]
                        }

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

        except Exception as error:

            st.error(
                f"Unable to read uploaded image: {error}"
            )

    # DISPLAY RESULTS

    if st.session_state.result is not None:

        result = st.session_state.result

        st.markdown("<hr>", unsafe_allow_html=True)

        st.header("Classification Result")

        name = result["class"]

        confidence = (
            result["probabilities"][result["index"]] * 100
        )

        with st.container(border=True):

            st.markdown(
                '<div class="eyebrow">MODEL PREDICTION</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div style="
                    font-family:Manrope;
                    font-size:38px;
                    font-weight:800;
                    color:{COLORS[name]};
                ">
                    {name}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write(
                f"Model confidence: {confidence:.2f}%"
            )

        st.subheader("Class Probability Distribution")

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
            color="#83B99C"
        )

        cols = st.columns(3)

        for col, category, probability in zip(
            cols,
            CLASSES,
            result["probabilities"]
        ):

            with col:

                with st.container(border=True):

                    st.markdown(
                        f'<div class="eyebrow">'
                        f'{category.upper()}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"""
                        <h2 style="
                            color:{COLORS[category]} !important;
                            text-align:center;
                        ">
                            {probability * 100:.1f}%
                        </h2>
                        """,
                        unsafe_allow_html=True
                    )

        st.markdown("<hr>", unsafe_allow_html=True)

        st.header("Grad-CAM Visual Explanation")

        st.caption(
            "The heatmap illustrates regions that influence "
            "the model's prediction. It is not a confirmed "
            "tumour segmentation or diagnostic boundary."
        )

        heatmap = generate_gradcam(
            model,
            result["tensor"],
            result["index"]
        )

        show_gradcam(
            result["image"],
            heatmap
        )

        st.warning(
            "OsteoXAI is a research prototype, not a "
            "clinically validated diagnostic tool."
        )


# =========================================================
# 10. ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.header("About OsteoXAI")

    with st.container(border=True):

        st.markdown(
            '<div class="eyebrow">PROJECT OVERVIEW</div>',
            unsafe_allow_html=True
        )

        st.subheader("Bone Tumor Classification Intelligence")

        st.write(
            "OsteoXAI is an academic deep learning research "
            "prototype designed to classify bone X-ray images "
            "into Normal, Benign and Malignant categories."
        )

        st.write(
            "The model uses EfficientNetB0-based transfer "
            "learning and Grad-CAM visualization to explore "
            "the image regions influencing its predictions."
        )

    st.subheader("Model Components")

    cols = st.columns(3)

    components = [
        (
            "01",
            "EfficientNetB0",
            "Image feature extraction."
        ),
        (
            "02",
            "Transfer Learning",
            "Fine-tuned image classification."
        ),
        (
            "03",
            "Grad-CAM",
            "Visual model explainability."
        )
    ]

    for col, (number, title, description) in zip(
        cols,
        components
    ):

        with col:

            with st.container(border=True):

                st.markdown(
                    f'<div class="eyebrow">{number}</div>',
                    unsafe_allow_html=True
                )

                st.subheader(title)

                st.caption(description)

    st.subheader("Classification Categories")

    for category in CLASSES:

        with st.container(border=True):

            st.markdown(
                f"**{category}**"
            )

            st.write(DESCRIPTIONS[category])

    st.info(
        "This application is intended for academic research "
        "and demonstration, not clinical diagnosis, screening "
        "or treatment decisions."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown(
    '<div class="brand" style="text-align:center;'
    'font-size:23px;">OSTEO<span>XAI</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="brand-sub" style="text-align:center;">'
    'BONE TUMOR CLASSIFICATION INTELLIGENCE'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "Academic Research Prototype · Explainable Deep Learning"
)

st.caption(
    "Not intended for clinical diagnosis."
)


