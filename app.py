
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import requests
import base64
import re

from PIL import Image
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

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
ASSETS = ROOT / "assets"

CLASSES = ["Normal", "Benign", "Malignant"]

COLORS = {
    "Normal": "#80B99C",
    "Benign": "#C9AC72",
    "Malignant": "#CF858B"
}

DESCRIPTIONS = {
    "Normal": "Radiographs showing no classified bone tumour pattern.",
    "Benign": "Radiographs depicting non-malignant bone lesions.",
    "Malignant": "Radiographs depicting malignant bone lesions."
}

MODEL_CANDIDATES = [
    ROOT / "osteoxai_best.keras",
    ROOT / "models" / "osteoxai_best.keras",
    ROOT / "model" / "osteoxai_best.keras"
]

# Image-source configuration
# The repository identifier is kept separate from visible UI text.

IMAGE_REPOSITORY = "MedOtter/" + "BT" + "XRD"

HF_API = "https://datasets-server.huggingface.co"


# =========================================================
# 2. LOCAL IMAGE LOADING
# =========================================================

def find_local_image(candidates):

    for path in candidates:

        if path.exists() and path.is_file():

            try:
                return Image.open(path).convert("RGB")

            except Exception:
                continue

    return None


def load_hero_image():

    candidates = [
        ROOT / "hero.png",
        ASSETS / "hero.png",
        ROOT / "images" / "hero.png"
    ]

    return find_local_image(candidates)


def load_class_image(category):

    name = category.lower()

    candidates = [
        ASSETS / "classes" / f"{name}.jpg",
        ASSETS / "classes" / f"{name}.jpeg",
        ASSETS / "classes" / f"{name}.png",
        ASSETS / f"{name}.jpg",
        ASSETS / f"{name}.jpeg",
        ASSETS / f"{name}.png"
    ]

    return find_local_image(candidates)


# =========================================================
# 3. IMAGE SOURCE HANDLING
# =========================================================

def safe_int(value):

    try:
        return int(float(value or 0))
    except (ValueError, TypeError):
        return 0


def download_image(image_data):

    if not image_data:
        return None

    try:

        # Direct image URL or embedded image data

        if isinstance(image_data, str):

            if image_data.startswith("data:image"):

                encoded = image_data.split(",", 1)[1]

                return base64.b64decode(encoded)

            if image_data.startswith("http"):

                response = requests.get(
                    image_data,
                    timeout=20,
                    headers={
                        "User-Agent": "OsteoXAI/1.0"
                    }
                )

                response.raise_for_status()

                return response.content

            return None

        if not isinstance(image_data, dict):
            return None

        # Image encoded directly in API response

        encoded = image_data.get("bytes")

        if encoded:

            if isinstance(encoded, str):
                return base64.b64decode(encoded)

            return encoded

        # Image hosted externally

        image_url = image_data.get("src")

        if image_url:

            if image_url.startswith("//"):
                image_url = "https:" + image_url

            response = requests.get(
                image_url,
                timeout=20,
                headers={
                    "User-Agent": "OsteoXAI/1.0"
                }
            )

            response.raise_for_status()

            return response.content

        # Fallback for image paths

        image_path = image_data.get("path")

        if image_path:

            url = (
                "https://huggingface.co/datasets/"
                + IMAGE_REPOSITORY
                + "/resolve/main/"
                + quote(str(image_path), safe="/")
            )

            response = requests.get(
                url,
                timeout=20,
                headers={
                    "User-Agent": "OsteoXAI/1.0"
                }
            )

            response.raise_for_status()

            return response.content

    except Exception:
        return None

    return None


def get_category(row):

    malignant = safe_int(row.get("malignant"))
    benign = safe_int(row.get("benign"))
    tumor = safe_int(row.get("tumor"))

    if malignant == 1:
        return "Malignant"

    if benign == 1:
        return "Benign"

    if tumor == 0:
        return "Normal"

    return None


# =========================================================
# 4. RETRIEVE ORIGINAL REFERENCE RADIOGRAPHS
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_reference_samples():

    samples = {
        "Normal": None,
        "Benign": None,
        "Malignant": None
    }

    session = requests.Session()

    session.headers.update({
        "User-Agent": "OsteoXAI/1.0"
    })

    try:

        # Automatically discover available configuration and split

        split_response = session.get(
            f"{HF_API}/splits",
            params={
                "dataset": IMAGE_REPOSITORY
            },
            timeout=20
        )

        split_response.raise_for_status()

        split_data = split_response.json()

        available_splits = split_data.get("splits", [])

        config = "default"
        split = "train"

        if available_splits:

            train_split = next(
                (
                    item for item in available_splits
                    if item.get("split") == "train"
                ),
                available_splits[0]
            )

            config = train_split.get("config", config)
            split = train_split.get("split", split)

        # Retrieve original radiographs in batches

        for offset in range(0, 3746, 100):

            if all(
                value is not None
                for value in samples.values()
            ):
                break

            try:

                response = session.get(
                    f"{HF_API}/rows",
                    params={
                        "dataset": IMAGE_REPOSITORY,
                        "config": config,
                        "split": split,
                        "offset": offset,
                        "length": 100
                    },
                    timeout=25
                )

                response.raise_for_status()

                rows = response.json().get("rows", [])

                if not rows:
                    break

                for item in rows:

                    row = item.get("row", {})

                    category = get_category(row)

                    if not category:
                        continue

                    if samples[category] is not None:
                        continue

                    image_data = row.get("image")

                    image_bytes = download_image(image_data)

                    if image_bytes:

                        # Validate that downloaded content is an image

                        try:

                            with Image.open(
                                BytesIO(image_bytes)
                            ) as check:

                                check.verify()

                            samples[category] = image_bytes

                        except Exception:
                            continue

            except requests.RequestException:
                continue

    except Exception:
        pass

    finally:
        session.close()

    return samples


# =========================================================
# 5. THEME AND STYLING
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
    object-fit: contain;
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

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 6. MODEL LOADING
# =========================================================

@st.cache_resource
def load_model():

    for path in MODEL_CANDIDATES:

        if path.exists():

            return tf.keras.models.load_model(
                str(path),
                compile=False
            )

    return None


# =========================================================
# 7. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    array = tf.keras.utils.img_to_array(image)

    array = tf.image.resize_with_pad(
        array,
        224,
        224
    )

    return tf.expand_dims(array, axis=0)


# =========================================================
# 8. GRAD-CAM
# =========================================================

def generate_gradcam(model, image_tensor, class_index):

    try:

        target_layer = None

        for layer in reversed(model.layers):

            if isinstance(
                layer,
                tf.keras.layers.Conv2D
            ):

                target_layer = layer
                break

        if target_layer is None:

            for layer in reversed(model.layers):

                if isinstance(
                    layer,
                    tf.keras.Model
                ):

                    for sublayer in reversed(layer.layers):

                        if isinstance(
                            sublayer,
                            tf.keras.layers.Conv2D
                        ):

                            target_layer = sublayer
                            break

                if target_layer is not None:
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

        heatmap /= (
            tf.reduce_max(heatmap) + 1e-8
        )

        return heatmap.numpy()

    except Exception:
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

    fig, ax = plt.subplots(figsize=(7, 5))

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
# 9. NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

left, right = st.columns([2, 1])

with left:

    st.markdown("""
    <div class="brand">
        OSTEO<span>XAI</span>
    </div>

    <div class="brand-sub">
        BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)

with right:

    selected_page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed",
        index=[
            "Home",
            "Analyze X-ray",
            "About"
        ].index(st.session_state.page)
    )

    st.session_state.page = selected_page

st.markdown("<hr>", unsafe_allow_html=True)


# =========================================================
# 10. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    # Load local hero image and original reference radiographs

    hero_image = load_hero_image()

    with st.spinner("Preparing reference radiographs..."):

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

        st.markdown("""
        <div class="hero-title">
            See Beyond<br>
            the <span>Image.</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="hero-text">
            Harness the power of deep learning to explore
            bone X-ray images through an intelligent
            three-class classification framework.

            <br><br>

            OsteoXAI combines transfer learning,
            image-based prediction and visual explainability
            to investigate Normal, Benign and Malignant
            categories. Move beyond a predicted label and
            examine the image regions that influence the
            model's output.
        </div>
        """, unsafe_allow_html=True)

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

        if hero_image is not None:

            st.image(
                hero_image,
                use_container_width=True
            )

        else:

            # Fallback to an original radiograph

            fallback = (
                reference_samples.get("Malignant")
                or reference_samples.get("Benign")
                or reference_samples.get("Normal")
            )

            if fallback:

                st.image(
                    Image.open(
                        BytesIO(fallback)
                    ).convert("RGB"),
                    use_container_width=True
                )

            else:

                st.warning(
                    "Hero image not found. "
                    "Add hero.png to the repository root "
                    "or assets folder."
                )

    st.markdown("<hr>", unsafe_allow_html=True)

    # THREE CLASS SECTION

    st.markdown("## Three-Class Classification")

    st.caption(
        "Explore the three bone X-ray categories recognized by the model."
    )

    cols = st.columns(3, gap="medium")

    for col, name in zip(cols, CLASSES):

        with col:

            st.markdown(
                f"""
                <div class="class-card"
                     style="border-top:3px solid {COLORS[name]};">

                    <div class="eyebrow">
                        BONE X-RAY CATEGORY
                    </div>

                    <div class="class-name">
                        {name}
                    </div>

                    <div class="class-caption">
                        {DESCRIPTIONS[name]}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

            image_data = reference_samples.get(name)

            # Prefer original dataset images

            if image_data:

                try:

                    reference_image = Image.open(
                        BytesIO(image_data)
                    ).convert("RGB")

                    st.image(
                        reference_image,
                        use_container_width=True,
                        caption=f"{name} reference radiograph"
                    )

                except Exception:

                    st.warning(
                        f"{name} reference image could not be displayed."
                    )

            else:

                # Local image fallback

                local_image = load_class_image(name)

                if local_image:

                    st.image(
                        local_image,
                        use_container_width=True,
                        caption=f"{name} reference radiograph"
                    )

                else:

                    st.info(
                        f"{name} reference image is currently unavailable."
                    )

    st.markdown("<hr>", unsafe_allow_html=True)

    # WORKFLOW

    st.markdown("## Analysis Workflow")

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

            st.markdown(
                f"""
                <div class="panel" style="min-height:155px;">

                    <div class="eyebrow">
                        {number}
                    </div>

                    <h3 style="font-size:19px;">
                        {title}
                    </h3>

                    <p style="font-size:13px;">
                        {description}
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<hr>", unsafe_allow_html=True)

    # PROJECT SUMMARY

    st.markdown("### Research Prototype")

    st.markdown("""
    <div class="panel">

        <h3>Explainable Bone Tumor Classification</h3>

        <p>
            EfficientNetB0 · Transfer Learning ·
            Three-Class Classification · Grad-CAM
        </p>

        <p>
            An academic research implementation that
            integrates deep learning-based image
            classification with visual interpretation
            to examine model predictions across
            three bone X-ray categories.
        </p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. ANALYZE X-RAY PAGE
# =========================================================

elif st.session_state.page == "Analyze X-ray":

    st.markdown("## Analyze Your X-ray")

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
        type=["jpg", "jpeg", "png"],
        key="xray_upload"
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        left, right = st.columns(2)

        with left:

            st.image(
                image,
                caption="Uploaded radiograph",
                use_container_width=True
            )

        with right:

            st.markdown("### Image Information")

            st.markdown("""
            <div class="panel">

                <p>Input resolution: 224 × 224</p>
                <p>Architecture: EfficientNetB0</p>
                <p>Learning: Transfer Learning</p>
                <p>Output: Three Classes</p>

            </div>
            """, unsafe_allow_html=True)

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

                    index = int(
                        np.argmax(probabilities)
                    )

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

    if "result" in st.session_state:

        result = st.session_state.result

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## Classification Result")

        name = result["class"]

        confidence = (
            result["probabilities"][result["index"]] * 100
        )

        st.markdown(
            f"""
            <div class="panel"
                 style="border-left:4px solid {COLORS[name]};">

                <div class="eyebrow">
                    MODEL PREDICTION
                </div>

                <div style="
                    font-family:Manrope;
                    font-size:38px;
                    font-weight:800;
                    color:{COLORS[name]};">

                    {name}

                </div>

                <p>
                    Model confidence: {confidence:.2f}%
                </p>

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
            color="#83B99C"
        )

        cols = st.columns(3)

        for col, category, probability in zip(
            cols,
            CLASSES,
            result["probabilities"]
        ):

            with col:

                st.markdown(
                    f"""
                    <div class="metric-card">

                        <div class="eyebrow">
                            {category.upper()}
                        </div>

                        <h2 style="
                            color:{COLORS[category]} !important;">

                            {probability*100:.1f}%

                        </h2>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## Grad-CAM Visual Explanation")

        st.caption(
            "The heatmap illustrates regions that influence "
            "the model's prediction. It is not a confirmed "
            "tumor segmentation or diagnostic boundary."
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
# 12. ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    <div class="panel">

        <div class="eyebrow">
            PROJECT OVERVIEW
        </div>

        <h2>
            Bone Tumor Classification Intelligence
        </h2>

        <p>
            OsteoXAI is an academic deep learning research
            prototype designed to classify bone X-ray images
            into Normal, Benign and Malignant categories.
        </p>

        <p>
            The model uses EfficientNetB0-based transfer
            learning and Grad-CAM visualization to explore
            the image regions influencing its predictions.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Components")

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

            st.markdown(
                f"""
                <div class="panel">

                    <div class="eyebrow">
                        {number}
                    </div>

                    <h3>{title}</h3>

                    <p>{description}</p>

                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("### Classification Categories")

    for category in CLASSES:

        st.markdown(
            f"**{category}:** {DESCRIPTIONS[category]}"
        )

    st.info(
        "This application is intended for academic "
        "research and demonstration, not clinical diagnosis."
    )


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;padding:20px;">

    <div class="brand" style="font-size:23px;">
        OSTEO<span>XAI</span>
    </div>

    <div class="brand-sub">
        BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>

    <p style="font-size:11px;margin-top:18px;">
        Academic Research Prototype · Explainable Deep Learning
    </p>

    <p style="font-size:10px;color:#858E89;">
        Not intended for clinical diagnosis.
    </p>

</div>
""", unsafe_allow_html=True)


 
