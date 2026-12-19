
import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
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
# 2. HTML RENDERING HELPER
# =========================================================

def render_html(content):
    """
    Use Streamlit's dedicated HTML renderer.
    Prevents HTML markup from appearing as visible text.
    """
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)


# =========================================================
# 3. ACTUAL BTXRD IMAGE RETRIEVAL
# =========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def get_btxrd_samples():

    dataset = "MedOtter/BTXRD"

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
                    "dataset": dataset,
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

            if all(v is not None for v in samples.values()):
                break

        except Exception:
            continue

    return samples


# =========================================================
# 4. GRAPHITE / CHARCOAL THEME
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

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #111315 !important;
    color: #F0F2F1 !important;
    font-family: 'DM Sans', sans-serif !important;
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
    color: #F0F2F1 !important;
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
    padding: 20px;
    min-height: 150px;
    margin-bottom: 10px;
}

.class-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    color: #F0F2F1;
    margin-top: 12px;
    margin-bottom: 8px;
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
    border: 1px solid #343A3D;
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

[data-testid="stRadio"] label {
    color: #D8DFDA !important;
}

footer, #MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. ORIGINAL MEDICAL-IMAGING HERO VISUAL
# =========================================================

def create_hero_visual():

    fig, ax = plt.subplots(figsize=(7, 5))

    fig.patch.set_facecolor("#191D20")
    ax.set_facecolor("#191D20")

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # Outer frame
    frame = patches.FancyBboxPatch(
        (0.2, 0.2), 9.6, 6.6,
        boxstyle="round,pad=0.15",
        linewidth=1.1,
        edgecolor="#46534E",
        facecolor="#1A2221"
    )

    ax.add_patch(frame)

    # Central radiograph viewing area
    viewer = patches.FancyBboxPatch(
        (3.3, 0.8), 3.4, 5.3,
        boxstyle="round,pad=0.12",
        linewidth=1.2,
        edgecolor="#71877B",
        facecolor="#111718"
    )

    ax.add_patch(viewer)

    # Stylized long-bone silhouette
    bone_vertices = [
        (4.45, 5.5),
        (4.05, 5.75),
        (3.9, 5.3),
        (4.1, 4.5),
        (4.45, 3.7),
        (4.65, 3.1),
        (4.35, 2.3),
        (4.05, 1.5),
        (4.45, 1.15),
        (5.1, 1.4),
        (5.4, 2.3),
        (5.1, 3.2),
        (5.4, 4.1),
        (5.7, 5.0),
        (5.35, 5.7),
        (4.85, 5.8),
        (4.45, 5.5)
    ]

    bone_codes = [
        MplPath.MOVETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CLOSEPOLY
    ]

    bone = patches.PathPatch(
        MplPath(bone_vertices, bone_codes),
        facecolor="#B9C9C0",
        edgecolor="#D9E6DF",
        linewidth=1.5,
        alpha=0.88
    )

    ax.add_patch(bone)

    # Illustrative region of interest
    lesion = patches.Ellipse(
        (5.05, 3.65),
        0.85,
        1.0,
        angle=-20,
        facecolor="#D68B87",
        edgecolor="#F0B4A8",
        linewidth=1.5,
        alpha=0.65
    )

    ax.add_patch(lesion)

    # Dashed attention region
    attention = patches.Ellipse(
        (5.05, 3.65),
        1.25,
        1.45,
        angle=-20,
        fill=False,
        edgecolor="#E5A59D",
        linewidth=1.5,
        linestyle="--"
    )

    ax.add_patch(attention)

    # Feature connection lines
    connections = [
        ((1.4, 5.5), (4.2, 4.8)),
        ((1.4, 3.5), (4.2, 3.5)),
        ((1.4, 1.5), (4.1, 2.3)),
        ((8.6, 5.5), (5.8, 4.8)),
        ((8.6, 3.5), (5.9, 3.5)),
        ((8.6, 1.5), (5.9, 2.3))
    ]

    for start, end in connections:

        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="#83B99C",
            linewidth=1.0,
            alpha=0.75
        )

        ax.scatter(
            [start[0]],
            [start[1]],
            color="#A5CEB6",
            s=28,
            zorder=5
        )

    # Labels
    labels = [
        (0.55, 5.85, "IMAGE INPUT"),
        (0.55, 3.85, "FEATURE MAP"),
        (0.55, 1.1, "X-RAY DATA"),
        (7.75, 5.85, "AI ANALYSIS"),
        (7.75, 3.85, "ATTENTION"),
        (7.75, 1.1, "OUTPUT")
    ]

    for x, y, label in labels:

        ax.text(
            x, y, label,
            fontsize=7.5,
            color="#B3C8BD",
            fontweight="bold",
            family="sans-serif"
        )

    ax.text(
        5,
        6.45,
        "RADIOGRAPHIC INTELLIGENCE",
        ha="center",
        fontsize=9,
        color="#9CC6AD",
        fontweight="bold",
        family="sans-serif"
    )

    ax.text(
        5,
        0.45,
        "DEEP LEARNING  ·  MEDICAL IMAGING  ·  EXPLAINABLE AI",
        ha="center",
        fontsize=7,
        color="#A9B8B0"
    )

    plt.tight_layout(pad=0.2)

    return fig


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
# 9. NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

left, right = st.columns([2, 1])

with left:

    render_html("""
    <div class="brand">
        OSTEO<span>XAI</span>
    </div>
    <div class="brand-sub">
        BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>
    """)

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

st.divider()


# =========================================================
# 10. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    with st.spinner("Loading actual BTXRD reference radiographs..."):
        btxrd_samples = get_btxrd_samples()

    hero_left, hero_right = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with hero_left:

        render_html("""
        <div class="eyebrow">
            AI-POWERED MEDICAL IMAGE RESEARCH
        </div>

        <div class="hero-title">
            See Beyond<br>
            the <span>Image.</span>
        </div>

        <div class="hero-text">
            An explainable deep learning research prototype
            focused on three-class bone tumor classification.
            Explore Normal, Benign and Malignant bone X-ray
            categories through AI-based predictions and
            visual explanations.
        </div>
        """)

        st.write("")

        render_html("""
        <div class="eyebrow">
            EFFICIENTNETB0 &nbsp; | &nbsp;
            TRANSFER LEARNING &nbsp; | &nbsp; GRAD-CAM
        </div>
        """)

        st.write("")

        if st.button("Explore X-ray Analysis →"):

            st.session_state.page = "Analyze X-ray"
            st.rerun()

    with hero_right:

        render_html("""
        <div class="eyebrow">
            RADIOGRAPHIC INTELLIGENCE
        </div>
        """)

        hero_fig = create_hero_visual()

        st.pyplot(
            hero_fig,
            use_container_width=True
        )

        plt.close(hero_fig)

    st.divider()

    # CLASSIFICATION SECTION

    st.markdown("## Three-Class Classification")

    st.caption(
        "Three categories recognized by the OsteoXAI model."
    )

    cols = st.columns(3, gap="medium")

    for col, name in zip(cols, CLASSES):

        with col:

            render_html(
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
                """
            )

            image_data = btxrd_samples.get(name)

            if image_data:

                try:

                    st.image(
                        Image.open(
                            __import__("io").BytesIO(image_data)
                        ),
                        use_container_width=True,
                        caption=f"Actual BTXRD {name} radiograph"
                    )

                except Exception:

                    st.warning(
                        f"{name} image could not be displayed."
                    )

            else:

                st.warning(
                    f"{name} reference image unavailable."
                )

    st.divider()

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

            render_html(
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
                """
            )

    st.divider()

    # PROJECT SUMMARY

    render_html("""
    <div class="panel">

        <div class="eyebrow">
            RESEARCH PROTOTYPE
        </div>

        <h3>
            Explainable Bone Tumor Classification
        </h3>

        <p>
            EfficientNetB0 · Transfer Learning ·
            Three-Class Classification · Grad-CAM
        </p>

        <p>
            An academic research implementation for
            exploring bone X-ray image classification.
        </p>

    </div>
    """)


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

            render_html("""
            <div class="panel">

                <p>Input resolution: 224 × 224</p>
                <p>Architecture: EfficientNetB0</p>
                <p>Learning: Transfer Learning</p>
                <p>Output: Three Classes</p>

            </div>
            """)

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

    if "result" in st.session_state:

        result = st.session_state.result

        st.divider()

        st.markdown("## Classification Result")

        name = result["class"]

        confidence = (
            result["probabilities"][result["index"]] * 100
        )

        render_html(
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
            """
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

                render_html(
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
                    """
                )

        st.divider()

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

    render_html("""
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
    """)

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

            render_html(
                f"""
                <div class="panel">

                    <div class="eyebrow">
                        {number}
                    </div>

                    <h3>{title}</h3>

                    <p>{description}</p>

                </div>
                """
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

st.divider()

render_html("""
<div style="
    text-align:center;
    padding:20px;
">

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
        Reference dataset: BTXRD, Yao et al., Scientific Data (2025).
    </p>

    <p style="font-size:10px;color:#858E89;">
        Not intended for clinical diagnosis.
    </p>

</div>
""")


      
