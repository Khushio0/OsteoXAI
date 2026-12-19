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
    page_title="OsteoXAI | Bone Tumour Intelligence",
    page_icon="O",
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
    ROOT / "model" / "osteoxai_best.keras",
    ROOT / "assets" / "osteoxai_best.keras"
]

HERO_CANDIDATES = [
    ROOT / "osteoxai_hero_visual.png",
    ROOT / "assets" / "osteoxai_hero_visual.png",
    ROOT / "images" / "osteoxai_hero_visual.png"
]


# =========================================================
# 2. THEME AND STYLING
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
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(40px, 5vw, 65px);
    line-height: 1.12;
    letter-spacing: -2.5px;
    font-weight: 800;
    color: #F2F4F3;
    margin: 18px 0;
}

.hero-title span {
    color: #83B99C;
}

.hero-text {
    color: #B4BCB8;
    font-size: 15px;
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

.stRadio > div {
    gap: 10px;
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
# 3. MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():

    for path in MODEL_CANDIDATES:

        if path.exists():

            try:
                model = tf.keras.models.load_model(
                    str(path),
                    compile=False
                )

                return model, str(path)

            except Exception as error:
                return None, f"Model loading error: {error}"

    return None, "Model file not found."


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    array = tf.keras.utils.img_to_array(image)

    array = tf.image.resize_with_pad(
        array,
        224,
        224
    )

    # Keep 0-255 pixel range.
    # This matches the training preprocessing described
    # for the current OsteoXAI model.

    return tf.expand_dims(array, axis=0)


# =========================================================
# 5. MODEL PREDICTION
# =========================================================

def get_probabilities(model, tensor):

    output = model(
        tensor,
        training=False
    )

    output = np.asarray(output)[0].astype("float64")

    if output.size != len(CLASSES):
        raise ValueError(
            f"Expected {len(CLASSES)} outputs, "
            f"but the model returned {output.size}."
        )

    # Convert logits to probabilities if necessary.

    if (
        np.any(output < 0)
        or not np.isclose(
            np.sum(output),
            1.0,
            atol=0.01
        )
    ):

        shifted = output - np.max(output)

        exp_values = np.exp(shifted)

        output = exp_values / np.sum(exp_values)

    else:

        output = output / np.sum(output)

    return output


# =========================================================
# 6. GRAD-CAM UTILITIES
# =========================================================

def find_last_conv_layer(model):

    """
    Recursively locate the final Conv2D layer.

    Supports:
    1. A flat functional model.
    2. A nested EfficientNetB0 backbone.
    3. Nested Keras models.
    """

    for layer in reversed(model.layers):

        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer

        if isinstance(layer, tf.keras.Model):

            found = find_last_conv_layer(layer)

            if found is not None:
                return found

    return None


def find_backbone(model):

    """
    Find the nested feature-extraction model.

    The backbone is selected using the presence
    of convolutional layers.
    """

    candidates = []

    for index, layer in enumerate(model.layers):

        if isinstance(layer, tf.keras.Model):

            conv_layers = [
                item for item in layer.layers
                if isinstance(item, tf.keras.layers.Conv2D)
            ]

            if conv_layers:

                candidates.append(
                    (index, layer)
                )

    if not candidates:
        return None, None

    # Select the nested model with the largest
    # number of convolutional layers.

    candidates.sort(
        key=lambda item: len([
            layer for layer in item[1].layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]),
        reverse=True
    )

    return candidates[0]


# =========================================================
# 7. GRAD-CAM FOR NESTED EFFICIENTNET MODELS
# =========================================================

def gradcam_nested_model(
    model,
    image_tensor,
    class_index
):

    backbone_index, backbone = find_backbone(model)

    if backbone is None:
        raise ValueError(
            "No nested CNN backbone was detected."
        )

    target_layer = find_last_conv_layer(backbone)

    if target_layer is None:
        raise ValueError(
            "No convolutional layer was found inside the backbone."
        )

    # Obtain the input tensor connected to the outer model.

    inbound_node = backbone._inbound_nodes[0]

    external_input = inbound_node.input_tensors

    if isinstance(external_input, (list, tuple)):
        external_input = external_input[0]

    # Model from original input to backbone input.

    prefix_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=external_input
    )

    # Model from backbone input to:
    # 1. Last convolutional feature maps
    # 2. Backbone output

    feature_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            target_layer.output,
            backbone.output
        ]
    )

    with tf.GradientTape() as tape:

        prefix_output = prefix_model(
            image_tensor,
            training=False
        )

        if isinstance(prefix_output, (list, tuple)):
            prefix_output = prefix_output[0]

        conv_output, backbone_output = feature_model(
            prefix_output,
            training=False
        )

        x = backbone_output

        # Replay the classification head after the backbone.

        for layer in model.layers[backbone_index + 1:]:

            if isinstance(layer, tf.keras.layers.InputLayer):
                continue

            x = layer(
                x,
                training=False
            )

        predictions = x

        loss = predictions[:, class_index]

    gradients = tape.gradient(
        loss,
        conv_output
    )

    if gradients is None:
        raise ValueError(
            "Gradients could not be calculated for the selected layer."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    feature_maps = conv_output

    heatmap = tf.reduce_sum(
        feature_maps * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    heatmap = tf.nn.relu(heatmap)

    heatmap = heatmap[0]

    maximum = tf.reduce_max(heatmap)

    heatmap = heatmap / (maximum + tf.keras.backend.epsilon())

    return heatmap.numpy()


# =========================================================
# 8. GRAD-CAM FOR FLAT MODELS
# =========================================================

def gradcam_flat_model(
    model,
    image_tensor,
    class_index
):

    target_layer = find_last_conv_layer(model)

    if target_layer is None:
        raise ValueError(
            "No Conv2D layer was found in the model."
        )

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
        raise ValueError(
            "The gradient calculation returned None."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_output * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    heatmap = tf.nn.relu(heatmap)

    heatmap = heatmap[0]

    maximum = tf.reduce_max(heatmap)

    heatmap = heatmap / (
        maximum + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# =========================================================
# 9. MAIN GRAD-CAM FUNCTION
# =========================================================

def generate_gradcam(
    model,
    image_tensor,
    class_index
):

    errors = []

    # First attempt: nested backbone.

    try:

        return gradcam_nested_model(
            model,
            image_tensor,
            class_index
        )

    except Exception as error:

        errors.append(
            f"Nested model approach: {error}"
        )

    # Second attempt: flat model.

    try:

        return gradcam_flat_model(
            model,
            image_tensor,
            class_index
        )

    except Exception as error:

        errors.append(
            f"Flat model approach: {error}"
        )

    raise RuntimeError(
        "\n".join(errors)
    )


# =========================================================
# 10. GRAD-CAM VISUALIZATION
# =========================================================

def show_gradcam(image, heatmap):

    if heatmap is None:

        st.warning(
            "Grad-CAM could not be generated."
        )

        return

    original = image.convert("RGB").resize(
        (224, 224)
    )

    original = np.asarray(original)

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32
    )

    heatmap = np.nan_to_num(
        heatmap,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    heatmap = np.maximum(
        heatmap,
        0
    )

    if np.max(heatmap) > 0:

        heatmap = heatmap / np.max(heatmap)

    heatmap = tf.image.resize(
        heatmap[..., np.newaxis],
        (224, 224)
    ).numpy().squeeze()

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.imshow(original)

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.42,
        vmin=0,
        vmax=1
    )

    ax.axis("off")

    fig.patch.set_facecolor("#191C1F")
    ax.set_facecolor("#191C1F")

    plt.tight_layout(pad=0)

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


# =========================================================
# 11. HERO IMAGE
# =========================================================

def get_hero_image():

    for path in HERO_CANDIDATES:

        if path.exists():

            try:
                return Image.open(path).convert("RGB")
            except Exception:
                continue

    return None


# =========================================================
# 12. NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "result" not in st.session_state:
    st.session_state.result = None


left, right = st.columns([2, 1])

with left:

    st.markdown("""
    <div class="brand">
        OSTEO<span>XAI</span>
    </div>

    <div class="brand-sub">
        BONE TUMOUR CLASSIFICATION INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)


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
# 13. HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    hero_left, hero_right = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with hero_left:

        st.markdown(
            '<div class="eyebrow">'
            'AI-POWERED BONE TUMOUR RESEARCH'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="hero-title">
            Decoding Bone<br>
            <span>Tumours Through AI.</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="hero-text">

            Explore bone tumour patterns through deep
            learning-driven radiographic analysis.

            OsteoXAI integrates EfficientNetB0-based
            transfer learning, three-class classification
            and Grad-CAM explainability to investigate
            Normal, Benign and Malignant bone X-ray
            categories.

            From radiographic patterns to AI-driven insights.
            Discover how deep learning interprets bone X-ray
            images and visualizes the regions influencing
            its predictions.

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

        hero_image = get_hero_image()

        if hero_image is not None:

            st.image(
                hero_image,
                use_container_width=True
            )

        else:

            st.warning(
                "Hero image not found. Add "
                "osteoxai_hero_visual.png to the repository "
                "root or assets folder."
            )


    st.markdown("<hr>", unsafe_allow_html=True)

    # THREE CLASS SECTION

    st.markdown("## Three-Class Classification")

    st.caption(
        "Three categories recognized by the OsteoXAI model."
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

    st.markdown("### Research Prototype")

    st.markdown("""
    <div class="panel">

        <h3>Explainable Bone Tumour Classification</h3>

        <p>
            EfficientNetB0 · Transfer Learning ·
            Three-Class Classification · Grad-CAM
        </p>

        <p>
            An academic research implementation for
            exploring bone X-ray image classification.
        </p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. ANALYZE X-RAY PAGE
# =========================================================

elif st.session_state.page == "Analyze X-ray":

    st.markdown("## Analyze Your X-ray")

    st.caption(
        "Upload a bone X-ray image to explore model "
        "predictions and visual explanations."
    )

    model, model_status = load_model()

    if model is None:

        st.error(
            f"Unable to load the model. {model_status}"
        )

        st.info(
            "Check that osteoxai_best.keras is uploaded "
            "to the repository root, models folder, "
            "model folder, or assets folder."
        )


    uploaded = st.file_uploader(
        "Upload bone X-ray",
        type=["jpg", "jpeg", "png"],
        key="xray_uploader"
    )


    if uploaded is not None:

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

                    with st.spinner(
                        "Analyzing radiograph..."
                    ):

                        tensor = preprocess_image(image)

                        probabilities = get_probabilities(
                            model,
                            tensor
                        )

                        index = int(
                            np.argmax(probabilities)
                        )

                        st.session_state.result = {
                            "image": image.copy(),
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
                f"Unable to read the uploaded image: {error}"
            )


    # =====================================================
    # 15. CLASSIFICATION RESULTS
    # =====================================================

    if st.session_state.result is not None:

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
                    Model score: {confidence:.2f}%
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

                            {probability * 100:.1f}%

                        </h2>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # =================================================
        # 16. GRAD-CAM EXPLANATION
        # =================================================

        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown("## Grad-CAM Visual Explanation")

        st.caption(
            "The heatmap highlights image regions that "
            "contribute to the selected model prediction. "
            "It does not represent tumour segmentation "
            "or a confirmed diagnostic boundary."
        )

        try:

            with st.spinner(
                "Generating Grad-CAM visualization..."
            ):

                heatmap = generate_gradcam(
                    model,
                    result["tensor"],
                    result["index"]
                )

            if heatmap is not None:

                show_gradcam(
                    result["image"],
                    heatmap
                )

                st.success(
                    "Grad-CAM visualization generated."
                )

            else:

                st.warning(
                    "The model did not return a usable heatmap."
                )

        except Exception as error:

            st.error(
                "Grad-CAM could not be connected to this "
                "model architecture."
            )

            with st.expander("Technical details"):

                st.code(
                    str(error)
                )

            st.info(
                "The classification result may still be available. "
                "Grad-CAM requires a differentiable connection "
                "between the selected convolutional layer and "
                "the model output."
            )


        st.warning(
            "OsteoXAI is an academic research prototype. "
            "Its predictions and visualizations are not "
            "clinically validated and must not be used "
            "for diagnosis or treatment decisions."
        )


        if st.button("Clear Result"):

            st.session_state.result = None

            st.rerun()


# =========================================================
# 17. ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.markdown("## About OsteoXAI")

    st.markdown("""
    <div class="panel">

        <div class="eyebrow">
            PROJECT OVERVIEW
        </div>

        <h2>
            Bone Tumour Classification Intelligence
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
# 18. FOOTER
# =========================================================

st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;padding:20px;">

    <div class="brand" style="font-size:23px;">
        OSTEO<span>XAI</span>
    </div>

    <div class="brand-sub">
        BONE TUMOUR CLASSIFICATION INTELLIGENCE
    </div>

    <p style="font-size:11px;margin-top:18px;">
        Academic Research Prototype · Explainable Deep Learning
    </p>

    <p style="font-size:10px;color:#858E89;">
        For research and educational purposes only.
    </p>

    <p style="font-size:10px;color:#858E89;">
        Not intended for clinical diagnosis.
    </p>

</div>
""", unsafe_allow_html=True)



  

