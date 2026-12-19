import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="OsteoXAI | Bone Tumour Classification",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "osteoxai_best.keras"

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60


# ---------------- CUSTOM DARK THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg: #111416;
    --panel: #1b2023;
    --line: #394448;
    --text: #edf1ef;
    --muted: #aab5b1;
    --green: #8db9a3;
}

html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(
        ellipse at 85% 8%,
        #26332f 0%,
        #171c1e 36%,
        #101315 78%
    ) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Manrope', sans-serif !important;
}

p, li, label {
    color: var(--muted);
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 1.25rem;
    font-weight: 800;
    letter-spacing: .12em;
    color: #eef3f0;
}

.brand span {
    color: var(--green);
}

.eyebrow {
    color: var(--green);
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .2em;
    text-transform: uppercase;
}

.hero {
    background: linear-gradient(
        120deg,
        rgba(37,47,46,.98),
        rgba(24,29,31,.96)
    );
    border: 1px solid #465650;
    border-radius: 22px;
    padding: 2.3rem;
    min-height: 265px;
    box-shadow: 0 18px 55px rgba(0,0,0,.20);
}

.hero h1 {
    font-size: clamp(2.2rem, 5vw, 3.6rem);
    line-height: 1.05;
    margin: .6rem 0 1rem;
}

.hero h1 span {
    color: var(--green);
}

.hero p {
    max-width: 650px;
    font-size: 1.02rem;
    line-height: 1.75;
}

.panel {
    background: linear-gradient(145deg, #222a2c, #191e20);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.2rem;
}

.small-label {
    color: var(--green);
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
}

.caption {
    color: #9eaaa5;
    font-size: .82rem;
    line-height: 1.55;
}

div[data-testid="stFileUploader"] {
    background: #202729;
    border: 1px dashed #71887d;
    border-radius: 15px;
    padding: .7rem;
}

div[data-testid="stFileUploader"] label {
    color: #e7eeea !important;
}

.stButton > button {
    background: #789f8c;
    color: #101614;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    padding: .65rem 1.2rem;
}

.stButton > button:hover {
    background: #a0c6b0;
    color: #101614;
}

div[role="radiogroup"] {
    gap: .5rem;
}

div[role="radiogroup"] label {
    background: #202729;
    border: 1px solid #3b4844;
    border-radius: 10px;
    padding: .45rem .9rem;
    color: #e5ece8 !important;
}

div[data-testid="stMetric"] {
    background: #202729;
    border: 1px solid #3b4844;
    border-radius: 14px;
    padding: 1rem;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #edf3ef !important;
}

hr {
    border-color: #3a4542;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Add osteoxai_best.keras "
            "to the repository root."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ---------------- IMAGE PREPROCESSING ----------------

def prepare_image(pil_image):

    arr = np.asarray(
        pil_image.convert("RGB")
    )

    tensor = tf.convert_to_tensor(
        arr,
        dtype=tf.float32
    )

    tensor = tf.image.resize_with_pad(
        tensor,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Preserve 0–255 pixel values to match training.

    return tf.expand_dims(tensor, axis=0)


# ---------------- FIND EFFICIENTNET BACKBONE ----------------

def find_backbone(model):

    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "efficientnet" in (
            layer.name.lower()
            + layer.__class__.__name__.lower()
        )
    ]

    if not candidates:
        candidates = [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.Model)
        ]

    if not candidates:
        raise ValueError(
            "EfficientNet backbone was not found."
        )

    return candidates[0]


# ---------------- GRAD-CAM ----------------

def make_gradcam(model, image_batch, class_index):

    backbone = find_backbone(model)

    conv_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if not conv_layers:
        raise ValueError(
            "No convolutional layer found for Grad-CAM."
        )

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

            if isinstance(
                layer,
                tf.keras.layers.InputLayer
            ):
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

        score = x[:, class_index]

    grads = tape.gradient(
        score,
        conv_outputs
    )

    if grads is None:
        raise ValueError(
            "Grad-CAM gradients could not be calculated."
        )

    weights = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap /= (
        tf.reduce_max(heatmap)
        + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# ---------------- HEATMAP OVERLAY ----------------

def make_overlay(
    image_tensor,
    heatmap,
    alpha=0.38
):

    base = np.clip(
        image_tensor[0].numpy(),
        0,
        255
    ).astype(np.uint8)

    heat = Image.fromarray(
        np.uint8(255 * heatmap)
    ).resize(
        (base.shape[1], base.shape[0]),
        Image.Resampling.BILINEAR
    )

    color = cm.get_cmap("jet")(
        np.asarray(heat) / 255.0
    )[..., :3]

    color = np.uint8(255 * color)

    overlay = np.uint8(
        np.clip(
            (1-alpha) * base + alpha * color,
            0,
            255
        )
    )

    return Image.fromarray(overlay)


# ---------------- BONE ILLUSTRATIONS ----------------

def schematic(
    title,
    subtitle,
    accent,
    lesion=False,
    aggressive=False
):

    lesion_shape = ""

    if lesion:

        lesion_shape = """
        <ellipse cx="150" cy="105"
        rx="22" ry="17"
        fill="#d7dadd" opacity=".92"/>

        <ellipse cx="150" cy="105"
        rx="12" ry="9"
        fill="#68747a" opacity=".9"/>
        """

    if aggressive:

        lesion_shape += """
        <path d="M130 87 L145 96 L135 111
        L153 119 L142 132 L166 119
        L157 104 L174 91"
        stroke="#d7dadd"
        stroke-width="7"
        fill="none"
        opacity=".9"/>
        """

    svg = f"""
    <div style="
        background:linear-gradient(145deg,#242c2f,#171c1f);
        border:1px solid #3b4847;
        border-radius:15px;
        padding:12px;
        text-align:center;
    ">

    <svg viewBox="0 0 300 190"
         width="100%"
         role="img"
         aria-label="{title} illustrative bone diagram">

        <rect x="2" y="2"
        width="296" height="186"
        rx="12"
        fill="#101719"/>

        <g opacity=".18"
        stroke="#9bb0b3"
        stroke-width="1">

        <path d="
        M15 35H285
        M15 70H285
        M15 105H285
        M15 140H285"/>

        <path d="
        M55 12V178
        M105 12V178
        M155 12V178
        M205 12V178
        M255 12V178"/>

        </g>

        <path d="
        M137 26 C119 15 106 27 112 43
        L127 73 L127 119 L111 151
        C104 168 122 179 137 164
        L150 139 L163 164
        C178 179 196 168 189 151
        L173 119 L173 73 L188 43
        C194 27 181 15 163 26
        L150 48 Z"
        fill="#dce2e1"
        opacity=".92"/>

        {lesion_shape}

        <path d="M150 49V139"
        stroke="#59676c"
        stroke-width="5"
        opacity=".6"/>

        <circle cx="150" cy="105"
        r="35"
        fill="none"
        stroke="{accent}"
        stroke-width="2"
        stroke-dasharray="4 5"
        opacity=".8"/>

    </svg>

    <div style="
        color:#e8efeb;
        font-weight:700;
        margin-top:5px;
    ">
        {title}
    </div>

    <div style="
        color:#9eaaa5;
        font-size:12px;
    ">
        {subtitle}
    </div>

    <div style="
        color:#71847b;
        font-size:10px;
        margin-top:5px;
    ">
        SCHEMATIC • NOT A CLINICAL X-RAY
    </div>

    </div>
    """

    return svg


# ---------------- HEADER ----------------

st.markdown(
    '<div class="brand">🦴 OSTEO<span>XAI</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="small-label">'
    'BONE TUMOUR CLASSIFICATION • RESEARCH PROTOTYPE'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ---------------- NAVIGATION ----------------

page = st.radio(
    "Navigation",
    ["Overview", "Analyze X-ray", "About"],
    horizontal=True,
    label_visibility="collapsed"
)


# ====================================================
#                    OVERVIEW
# ====================================================

if page == "Overview":

    c1, c2 = st.columns(
        [1.25, 0.85],
        gap="large"
    )

    with c1:

        st.markdown("""
        <div class="hero">

            <div class="eyebrow">
                AI-POWERED BONE IMAGING RESEARCH
            </div>

            <h1>
                See beyond<br>
                the <span>X-ray.</span>
            </h1>

            <p>
                OsteoXAI explores three-class bone X-ray
                image classification with an EfficientNetB0
                deep-learning model and Grad-CAM
                visual explanations.
            </p>

            <p style="
                font-size:.85rem;
                color:#9eaaa5;
            ">
                Normal &nbsp; • &nbsp;
                Benign &nbsp; • &nbsp;
                Malignant
            </p>

        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="small-label">'
            'IMAGING CONCEPT'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            schematic(
                "Bone lesion visualization",
                "Illustrative bone structure",
                "#8db9a3",
                True,
                True
            ),
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    st.write("")

    st.subheader("The analysis pathway")

    steps = st.columns(4)

    workflow = [
        ("01", "Upload",
         "Add a JPG or PNG bone X-ray.", "📤"),

        ("02", "Process",
         "224 × 224 image preparation.", "⚙️"),

        ("03", "Classify",
         "EfficientNetB0 predicts a class.", "🧠"),

        ("04", "Explain",
         "Grad-CAM highlights influential regions.", "🔎")
    ]

    for col, (num, title, desc, emoji) in zip(
        steps,
        workflow
    ):

        with col:

            st.markdown(f"""
            <div class="panel"
                 style="min-height:155px">

                <div class="small-label">
                    STEP {num}
                </div>

                <div style="
                    font-size:1.6rem;
                    margin:.5rem 0;
                ">
                    {emoji}
                </div>

                <b style="color:#edf1ef">
                    {title}
                </b>

                <div class="caption"
                     style="margin-top:.35rem">
                    {desc}
                </div>

            </div>
            """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Three-class classification")

    classes = st.columns(3, gap="medium")

    class_info = [

        (
            "NORMAL",
            "Healthy bone appearance",
            "#75b89a",
            False,
            False
        ),

        (
            "BENIGN",
            "Non-malignant bone lesion",
            "#d0ad6c",
            True,
            False
        ),

        (
            "MALIGNANT",
            "Malignant bone lesion",
            "#d17b80",
            True,
            True
        )

    ]

    for col, (
        name,
        desc,
        accent,
        lesion,
        aggressive
    ) in zip(classes, class_info):

        with col:

            st.markdown(
                schematic(
                    name,
                    desc,
                    accent,
                    lesion,
                    aggressive
                ),
                unsafe_allow_html=True
            )

    st.info(
        "Select Analyze X-ray above to upload an image "
        "and view the model prediction and explanation."
    )


# ====================================================
#                  ANALYZE X-RAY
# ====================================================

elif page == "Analyze X-ray":

    st.title("Analyze a bone X-ray")

    st.caption(
        "Upload one JPG, JPEG or PNG image. "
        "The model returns its highest-scoring class "
        "and a Grad-CAM visualization."
    )

    uploaded = st.file_uploader(
        "Upload bone X-ray",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:

            original = Image.open(
                uploaded
            ).convert("RGB")

            input_tensor = prepare_image(
                original
            )

            with st.spinner(
                "Running image classification and Grad-CAM..."
            ):

                model = load_model()

                scores = np.asarray(
                    model.predict(
                        input_tensor,
                        verbose=0
                    )[0],
                    dtype=float
                )

                if len(scores) != 3:

                    raise ValueError(
                        "The model must return exactly "
                        "three class scores."
                    )

                pred_idx = int(
                    np.argmax(scores)
                )

                pred_name = CLASS_NAMES[pred_idx]

                heatmap = make_gradcam(
                    model,
                    input_tensor,
                    pred_idx
                )

                overlay = make_overlay(
                    input_tensor,
                    heatmap
                )

            st.markdown("---")

            left, right = st.columns(
                2,
                gap="large"
            )

            with left:

                st.markdown("#### Uploaded X-ray")

                st.image(
                    original,
                    use_container_width=True
                )

            with right:

                st.markdown("#### Grad-CAM overlay")

                st.image(
                    overlay,
                    use_container_width=True
                )

                st.caption(
                    "Highlighted regions indicate areas "
                    "influencing the selected model score. "
                    "They are not lesion segmentation."
                )

            st.markdown("---")

            st.subheader("Model output")

            result_col, score_col = st.columns(
                [1, 1.5],
                gap="large"
            )

            with result_col:

                st.markdown(
                    '<div class="panel">',
                    unsafe_allow_html=True
                )

                st.markdown(
                    '<div class="small-label">'
                    'PREDICTED CLASS'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <h2 style="
                        margin:.4rem 0;
                        color:#8db9a3;
                    ">
                        {pred_name}
                    </h2>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "Highest model score",
                    f"{scores[pred_idx]:.1%}"
                )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

            with score_col:

                st.markdown(
                    "#### Class score distribution"
                )

                for name, score in zip(
                    CLASS_NAMES,
                    scores
                ):

                    st.write(
                        f"**{name}** · {float(score):.1%}"
                    )

                    st.progress(
                        float(
                            np.clip(score, 0, 1)
                        )
                    )

            if scores[pred_idx] < LOW_SCORE_THRESHOLD:

                st.warning(
                    "The highest model score is below "
                    "the prototype's provisional 0.60 "
                    "threshold. Treat this output as uncertain."
                )

            else:

                st.info(
                    "Scores are model outputs and are not "
                    "calibrated clinical probabilities."
                )

        except Exception as exc:

            st.error(
                f"Image analysis could not be completed: {exc}"
            )

    else:

        st.markdown("""
        <div class="panel">

            <div class="small-label">
                READY FOR IMAGE INPUT
            </div>

            <h3>
                Start with a bone X-ray
            </h3>

            <p class="caption">
                Your uploaded image will be processed by
                the trained three-class model. The original
                image, class scores and Grad-CAM overlay
                will appear here.
            </p>

        </div>
        """, unsafe_allow_html=True)


# ====================================================
#                       ABOUT
# ====================================================

elif page == "About":

    st.title("About OsteoXAI")

    st.markdown("""
    <div class="panel">

        <div class="small-label">
            MODEL OVERVIEW
        </div>

        <h3>
            EfficientNetB0 · Transfer Learning · Fine-Tuning
        </h3>

        <p>
            OsteoXAI is a three-class bone X-ray image
            classification research prototype.
            The model was trained using an ImageNet-pretrained
            EfficientNetB0 backbone and fine-tuned for
            Normal, Benign and Malignant classification.
        </p>

        <p>
            <b style="color:#e9efeb">
                Training:
            </b>
            The training process achieved 85%+ accuracy.
            Test performance should be reported separately
            using the final untouched test-set results.
        </p>

        <p>
            <b style="color:#e9efeb">
                Explainability:
            </b>
            Grad-CAM provides a visual indication of image
            regions that contributed to the model score.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Research disclaimer")

    st.warning(
        "OsteoXAI is an academic research prototype, "
        "not a medical device. Its predictions and visual "
        "explanations are experimental and must not be used "
        "for diagnosis, screening, treatment decisions or "
        "clinical care. Consult a qualified healthcare "
        "professional for medical assessment."
    )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <div class="caption"
         style="text-align:center">

        OSTEOXAI · BONE TUMOUR CLASSIFICATION
        · ACADEMIC RESEARCH PROTOTYPE

    </div>
    """,
    unsafe_allow_html=True
)
