
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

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
ASSETS = ROOT / "assets"
CLASS_ASSETS = ASSETS / "classes"
HERO_IMAGE = ASSETS / "hero_ai.png"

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
# 2. LOCAL REFERENCE X-RAY IMAGE LOADING
# =========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_reference_samples():

    samples = {name: None for name in CLASSES}

    local_names = {
        "Normal": ["normal.jpg", "normal.png", "normal.jpeg"],
        "Benign": ["benign.jpg", "benign.png", "benign.jpeg"],
        "Malignant": ["malignant.jpg", "malignant.png", "malignant.jpeg"]
    }

    for category, filenames in local_names.items():

        for filename in filenames:

            path = CLASS_ASSETS / filename

            if path.exists():

                samples[category] = path.read_bytes()
                break

    return samples


# =========================================================
# 3. THEME AND STYLING
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --background: #111315;
    --surface: #1A1D20;
    --surface2: #202427;
    --border: #363D40;
    --green: #83B99C;
    --white: #F1F3F2;
    --muted: #AAB2AE;
}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #111315 !important;
    color: var(--white) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stHeader"] {
    background: #111315 !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.8rem;
    padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--white) !important;
    letter-spacing: -0.55px;
}

p, label, li {
    color: #B8C0BC;
}

hr {
    border-color: #363D40;
    margin: 30px 0;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #F3F5F4;
    line-height: 1.1;
}

.brand span {
    color: var(--green);
}

.brand-sub {
    font-size: 9px;
    letter-spacing: 3px;
    color: #A6B0AA;
    font-weight: 700;
    margin-top: 6px;
}

.eyebrow {
    color: #8BC6A8;
    font-size: 10px;
    letter-spacing: 2.8px;
    font-weight: 700;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(42px, 5vw, 66px);
    line-height: 1.08;
    letter-spacing: -2.7px;
    font-weight: 800;
    color: #F2F4F3;
    margin: 15px 0 18px 0;
}

.hero-title span {
    color: #83B99C;
}

.hero-text {
    color: #BAC2BE;
    font-size: 16px;
    line-height: 1.85;
    max-width: 650px;
}

.hero-visual {
    background: #171B1D;
    border: 1px solid #35413D;
    border-radius: 15px;
    padding: 8px;
    overflow: hidden;
}

.hero-visual img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 10px;
}

.class-card {
    background: #1B1F22;
    border: 1px solid #394144;
    border-radius: 12px;
    padding: 18px;
    min-height: 150px;
}

.class-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: #F0F2F1;
    margin: 7px 0;
}

.class-caption {
    font-size: 13px;
    line-height: 1.7;
    color: #B2BAB6;
}

.metric-card {
    background: #1B2022;
    border: 1px solid #394143;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

.panel {
    background: #1A1E21;
    border: 1px solid #373E41;
    border-radius: 13px;
    padding: 21px;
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

footer, #MainMenu {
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

            return tf.keras.models.load_model(
                str(path),
                compile=False
            )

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

    return tf.expand_dims(array, axis=0)


# =========================================================
# 6. GRAD-CAM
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

                if isinstance(layer, tf.keras.Model):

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
# 7. NAVIGATION
# =========================================================

if "page" not in st.session_state:

    st.session_state.page = "Home"


left, right = st.columns([2, 1])

with left:

    st.markdown(
        '<div class="brand">OSTEO<span>XAI</span></div>'
        '<div class="brand-sub">'
        'BONE TUMOR CLASSIFICATION INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )


with right:

    pages = [
        "Home",
        "Analyze X-ray",
        "About"
    ]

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

    with st.spinner(
        "Preparing radiographic reference images..."
    ):

        reference_samples = get_reference_samples()


    hero_left, hero_right = st.columns(
        [1.05, 0.95],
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
            '<div class="hero-title">'
            'See Beyond<br>the <span>Image.</span>'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="hero-text">'
            'Harness the power of deep learning to explore bone X-ray images '
            'through a three-class classification framework. OsteoXAI brings '
            'together transfer learning, image-based prediction and visual '
            'explainability to examine Normal, Benign and Malignant categories. '
            'Go beyond a predicted label and investigate the image regions '
            'that influence the model’s output.'
            '</div>',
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
            'DEEP LEARNING &amp; RADIOGRAPHIC INTELLIGENCE'
            '</div>',
            unsafe_allow_html=True
        )

        if HERO_IMAGE.exists():

            st.markdown(
                '<div class="hero-visual">',
                unsafe_allow_html=True
            )

            st.image(
                str(HERO_IMAGE),
                use_container_width=True
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

        else:

            st.warning(
                "Add the generated hero image at assets/hero_ai.png "
                "to display the deep-learning visual here."
            )


    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("## Three-Class Classification")

    st.caption(
        "Explore the three bone X-ray categories recognized by the model."
    )

    class_cols = st.columns(3, gap="medium")

    for col, name in zip(class_cols, CLASSES):

        with col:

            st.markdown(
                f'<div class="class-card" '
                f'style="border-top:3px solid {COLORS[name]};">'
                f'<div class="eyebrow">BONE X-RAY CATEGORY</div>'
                f'<div class="class-name">{name}</div>'
                f'<div class="class-caption">'
                f'{DESCRIPTIONS[name]}'
                f'</div>'
                f'</div>',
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

                st.info(
                    f"{name} reference image is currently unavailable."
                )


    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("## Analysis Workflow")

    st.caption(
        "From radiographic input to model prediction and visual explanation."
    )

    workflow = [

        (
            "01 / INPUT",
            "X-ray Upload",
            "Provide a bone radiograph for analysis."
        ),

        (
            "02 / PROCESS",
            "AI Analysis",
            "Image processing and EfficientNetB0 feature extraction."
        ),

        (
            "03 / EXPLAIN",
            "Grad-CAM",
            "Visualize image regions influencing the prediction."
        ),

        (
            "04 / OUTPUT",
            "Classification",
            "Review the model’s three-class probability scores."
        )
    ]

    workflow_cols = st.columns(4)

    for col, (number, title, description) in zip(
        workflow_cols,
        workflow
    ):

        with col:

            st.markdown(
                f'<div class="panel" style="min-height:160px;">'
                f'<div class="eyebrow">{number}</div>'
                f'<h3 style="font-size:19px;margin-top:10px;">'
                f'{title}</h3>'
                f'<p style="font-size:13px;line-height:1.65;">'
                f'{description}</p>'
                f'</div>',
                unsafe_allow_html=True
            )


    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("### Research Prototype")

    st.markdown(
        '<div class="panel">'
        '<h3>Explainable Bone Tumor Classification</h3>'
        '<p>EfficientNetB0 · Transfer Learning · '
        'Three-Class Classification · Grad-CAM</p>'
        '<p>An academic deep-learning implementation for exploring '
        'bone X-ray classification and model interpretability.</p>'
        '</div>',
        unsafe_allow_html=True
    )


# =========================================================
# 9. ANALYZE X-RAY PAGE
# =========================================================

elif st.session_state.page == "Analyze X-ray":

    st.markdown("## Analyze Your X-ray")

    st.caption(
        "Upload a bone X-ray image to explore model predictions "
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

            st.markdown(
                '<div class="panel">'
                '<p>Input resolution: 224 × 224</p>'
                '<p>Architecture: EfficientNetB0</p>'
                '<p>Learning approach: Transfer Learning</p>'
                '<p>Output: Three Classes</p>'
                '</div>',
                unsafe_allow_html=True
            )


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
            f'<div class="panel" '
            f'style="border-left:4px solid {COLORS[name]};">'
            '<div class="eyebrow">MODEL PREDICTION</div>'
            f'<div style="font-family:Manrope;font-size:38px;'
            f'font-weight:800;color:{COLORS[name]};">'
            f'{name}</div>'
            f'<p>Model confidence: {confidence:.2f}%</p>'
            '</div>',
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


        metric_cols = st.columns(3)

        for col, category, probability in zip(
            metric_cols,
            CLASSES,
            result["probabilities"]
        ):

            with col:

                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="eyebrow">{category.upper()}</div>'
                    f'<h2 style="color:{COLORS[category]} !important;">'
                    f'{probability*100:.1f}%</h2>'
                    f'</div>',
                    unsafe_allow_html=True
                )


        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## Grad-CAM Visual Explanation")

        st.caption(
            "The heatmap highlights image regions that influence "
            "the model’s prediction. It is not a confirmed tumour "
            "segmentation or diagnostic boundary."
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
            "OsteoXAI is a research prototype, "
            "not a clinically validated diagnostic tool."
        )


# =========================================================
# 10. ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown(
        '<div class="panel">'
        '<div class="eyebrow">PROJECT OVERVIEW</div>'
        '<h2>Bone Tumor Classification Intelligence</h2>'
        '<p>OsteoXAI is an academic deep-learning research prototype '
        'designed to classify bone X-ray images into Normal, Benign '
        'and Malignant categories.</p>'
        '<p>The model uses EfficientNetB0-based transfer learning '
        'and Grad-CAM visualization to explore image regions '
        'influencing its predictions.</p>'
        '</div>',
        unsafe_allow_html=True
    )


    st.markdown("### Model Components")

    components = [

        (
            "01",
            "EfficientNetB0",
            "Deep convolutional feature extraction."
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

    component_cols = st.columns(3)

    for col, (number, title, description) in zip(
        component_cols,
        components
    ):

        with col:

            st.markdown(
                f'<div class="panel">'
                f'<div class="eyebrow">{number}</div>'
                f'<h3>{title}</h3>'
                f'<p>{description}</p>'
                f'</div>',
                unsafe_allow_html=True
            )


    st.markdown("### Classification Categories")

    for category in CLASSES:

        st.markdown(
            f"**{category}:** {DESCRIPTIONS[category]}"
        )


    st.info(
        "This application is intended for academic research "
        "and demonstration, not clinical diagnosis."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown(
    '<div style="text-align:center;padding:20px;">'

    '<div class="brand" style="font-size:23px;">'
    'OSTEO<span>XAI</span>'
    '</div>'

    '<div class="brand-sub">'
    'BONE TUMOR CLASSIFICATION INTELLIGENCE'
    '</div>'

    '<p style="font-size:11px;margin-top:18px;">'
    'Academic Research Prototype · Explainable Deep Learning'
    '</p>'

    '<p style="font-size:10px;color:#858E89;">'
    'Not intended for clinical diagnosis.'
    '</p>'

    '</div>',
    unsafe_allow_html=True
)


                 
           
