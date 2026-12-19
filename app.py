
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path
import html

# ============================================================
# 1. CONFIGURATION
# ============================================================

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

# ============================================================
# 2. PREMIUM GRAPHITE + EMERALD THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 90% 5%, #263d34 0%, transparent 32%),
        radial-gradient(ellipse at 5% 60%, #202b29 0%, transparent 35%),
        linear-gradient(135deg,#101414,#171c1b 55%,#111615);
    color:#edf2ee;
    font-family:'DM Sans',sans-serif;
}

header[data-testid="stHeader"] {
    background:transparent;
}

.block-container {
    max-width:1320px;
    padding-top:2rem;
    padding-bottom:3rem;
}

h1,h2,h3,h4 {
    font-family:'Space Grotesk',sans-serif !important;
    color:#edf2ee !important;
}

p {
    color:#aab8b0;
    line-height:1.75;
}

hr {
    border-color:#394640;
}

footer {
    visibility:hidden;
}

#MainMenu {
    visibility:hidden;
}

.stRadio > label {
    display:none;
}

.stRadio div[role="radiogroup"] {
    gap:8px;
}

.stRadio div[role="radiogroup"] label {
    background:#202a27;
    border:1px solid #40544a;
    border-radius:9px;
    padding:7px 13px;
    color:#dbe7df;
}

.stRadio div[role="radiogroup"] label:has(input:checked) {
    background:#30473c;
    border-color:#8bb99f;
}

.stButton > button {
    background:#8bb99f;
    color:#101713;
    border:0;
    border-radius:9px;
    font-weight:700;
    padding:11px 23px;
}

.stButton > button:hover {
    background:#b1d1bd;
    color:#101713;
}

div[data-testid="stFileUploader"] {
    background:#202a27;
    border:1px dashed #769b84;
    border-radius:14px;
    padding:15px;
}

div[data-testid="stMetric"] {
    background:#202a27;
    border:1px solid #42554a;
    border-radius:13px;
    padding:17px;
}

div[data-testid="stProgress"] > div {
    background:#303d37;
}

div[data-testid="stProgress"] div[role="progressbar"] {
    background:#8bb99f;
}

div[data-testid="stAlert"] {
    border-radius:10px;
}

div[data-testid="stImage"] img {
    border-radius:12px;
}

.section-tag {
    color:#91bca1;
    font-size:11px;
    letter-spacing:3px;
    font-weight:700;
    text-transform:uppercase;
}

.muted {
    color:#a3b2a9;
    font-size:13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. HTML VISUAL RENDERER
# ============================================================

def visual(content, height=350):

    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
        * {{
            box-sizing:border-box;
        }}

        html,body {{
            margin:0;
            padding:0;
            background:transparent;
            font-family:Arial,sans-serif;
            overflow:hidden;
        }}

        </style>
        </head>

        <body>
        {content}
        </body>
        </html>
        """,
        height=height,
        scrolling=False
    )


# ============================================================
# 4. HERO MEDICAL ILLUSTRATION
# ============================================================

def hero_illustration():

    return """
    <div style="
    background:linear-gradient(145deg,#222e2a,#141b19);
    border:1px solid #435b4e;
    border-radius:22px;
    padding:15px;
    height:390px;
    display:flex;
    flex-direction:column;
    justify-content:center;
    ">

    <div style="
    color:#91bda1;
    letter-spacing:3px;
    font-size:10px;
    font-weight:bold;
    text-align:center;
    margin-bottom:5px;">
    RADIOGRAPHIC INTELLIGENCE
    </div>

    <svg viewBox="0 0 440 315" width="100%"
    xmlns="http://www.w3.org/2000/svg">

    <defs>
        <radialGradient id="glow">
            <stop offset="0%" stop-color="#80b99b"
            stop-opacity=".25"/>
            <stop offset="100%" stop-color="#111918"
            stop-opacity="0"/>
        </radialGradient>

        <filter id="blur">
            <feGaussianBlur stdDeviation="9"/>
        </filter>

        <linearGradient id="bone" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#f0f4ee"/>
            <stop offset="100%" stop-color="#8da99b"/>
        </linearGradient>
    </defs>

    <circle cx="220" cy="150" r="155" fill="url(#glow)"/>

    <rect x="110" y="12" width="220" height="275"
    rx="13" fill="#101817" stroke="#526b5c"/>

    <rect x="121" y="23" width="198" height="253"
    rx="7" fill="#1b2823"/>

    <!-- Bone-like radiographic structure -->

    <path d="
    M201 38
    C180 38 173 58 185 78
    L199 108
    L211 137
    L200 166
    L180 202
    L164 238
    C157 255 176 265 189 247
    L216 211
    L233 174
    L246 137
    L261 100
    C271 78 260 51 240 43
    C226 37 213 35 201 38Z"
    fill="url(#bone)" opacity=".83"/>

    <path d="M194 64 L215 101 L228 134 L217 174"
    stroke="#f0f5ef" stroke-width="3"
    fill="none" opacity=".55"/>

    <!-- Highlighted research region -->

    <ellipse cx="221" cy="148" rx="35" ry="42"
    fill="#c47d72" opacity=".27" filter="url(#blur)"/>

    <ellipse cx="221" cy="148" rx="24" ry="31"
    fill="none" stroke="#d58d80"
    stroke-width="2" stroke-dasharray="5 4"/>

    <circle cx="221" cy="148" r="4"
    fill="#d58d80"/>

    <!-- Neural connections -->

    <g stroke="#8fbea1" stroke-width="1.2"
    fill="none" opacity=".9">

        <path d="M221 148 L60 70 L38 70"/>
        <path d="M221 148 L380 70 L402 70"/>
        <path d="M221 148 L60 230 L38 230"/>
        <path d="M221 148 L380 230 L402 230"/>

        <path d="M221 148 L365 150"/>
        <path d="M221 148 L75 150"/>

    </g>

    <g fill="#a8cfb5">
        <circle cx="60" cy="70" r="4"/>
        <circle cx="380" cy="70" r="4"/>
        <circle cx="60" cy="230" r="4"/>
        <circle cx="380" cy="230" r="4"/>
        <circle cx="365" cy="150" r="4"/>
        <circle cx="75" cy="150" r="4"/>
    </g>

    <g font-size="9" fill="#a7c7b3"
    font-family="Arial" letter-spacing="1.5">
        <text x="20" y="54">IMAGE INPUT</text>
        <text x="335" y="54">AI ANALYSIS</text>
        <text x="20" y="252">FEATURE MAP</text>
        <text x="335" y="252">OUTPUT</text>
    </g>

    </svg>

    <div style="
    color:#a5c8b2;
    text-align:center;
    letter-spacing:2px;
    font-size:10px;">
    DEEP LEARNING · MEDICAL IMAGING · EXPLAINABLE AI
    </div>

    </div>
    """


# ============================================================
# 5. CLASSIFICATION VISUALS
# ============================================================

def class_illustration(kind):

    common_bone = """
    <path d="
    M105 22
    C84 28 82 48 95 68
    L113 96
    L96 130
    C84 151 102 169 119 153
    L145 116
    L160 78
    L171 51
    C178 30 149 14 130 19Z"
    fill="#c1d5c9" opacity=".86"/>
    """

    if kind == "Normal":

        detail = """
        <path d="M112 47 L137 81 L119 116"
        stroke="#eff5ef" stroke-width="3"
        fill="none" opacity=".8"/>
        """

    elif kind == "Benign":

        detail = """
        <ellipse cx="131" cy="91" rx="19" ry="25"
        fill="#d2b477" opacity=".85"/>
        <ellipse cx="131" cy="91" rx="11" ry="16"
        fill="#29362f" opacity=".8"/>
        """

    else:

        detail = """
        <path d="
        M127 55 L145 71 L166 65
        L155 91 L173 108 L147 107
        L126 130 L116 104 L96 96
        L119 80Z"
        fill="#c77d79" opacity=".9"/>
        """

    return f"""
    <div style="
    background:#1c2623;
    border:1px solid #405449;
    border-radius:16px;
    padding:12px;
    text-align:center;
    ">

    <svg viewBox="0 0 260 190" width="100%"
    xmlns="http://www.w3.org/2000/svg">

    <defs>
        <linearGradient id="bonebg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#202d28"/>
            <stop offset="100%" stop-color="#101817"/>
        </linearGradient>
    </defs>

    <rect x="5" y="5" width="250" height="180"
    rx="10" fill="url(#bonebg)"/>

    {common_bone}
    {detail}

    <circle cx="215" cy="42" r="3" fill="#8fb99e"/>
    <circle cx="215" cy="42" r="12"
    fill="none" stroke="#8fb99e" opacity=".5"/>

    </svg>

    <div style="
    color:#edf2ee;
    font-family:Arial;
    font-size:20px;
    font-weight:bold;
    margin:4px;">
    {kind}
    </div>

    <div style="
    font-size:12px;
    line-height:1.6;
    color:#aab8b0;
    padding:5px;">
    {
        {
        "Normal":"Reference category for normal bone appearance.",
        "Benign":"Non-malignant bone lesion category.",
        "Malignant":"Malignant bone lesion category."
        }[kind]
    }
    </div>

    </div>
    """


# ============================================================
# 6. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file osteoxai_best.keras was not found."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ============================================================
# 7. IMAGE PREPROCESSING
# ============================================================

def prepare_image(image):

    image = image.convert("RGB")

    arr = np.asarray(image)

    tensor = tf.convert_to_tensor(
        arr,
        dtype=tf.float32
    )

    tensor = tf.image.resize_with_pad(
        tensor,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    return tf.expand_dims(tensor, axis=0)


# ============================================================
# 8. GRAD-CAM
# ============================================================

def find_backbone(model):

    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "efficientnet" in layer.name.lower()
    ]

    if not candidates:
        raise ValueError(
            "EfficientNet backbone not found. "
            "Please inspect model.summary()."
        )

    return candidates[0]


def make_gradcam(model, image_batch, class_index):

    backbone = find_backbone(model)

    conv_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if not conv_layers:
        raise ValueError(
            "No convolutional layer found."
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

            if isinstance(layer, tf.keras.layers.InputLayer):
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

        predictions = x

        class_score = predictions[:, class_index]

    grads = tape.gradient(
        class_score,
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

    feature_map = conv_outputs[0]

    heatmap = tf.reduce_sum(
        feature_map * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


def overlay_heatmap(image_tensor, heatmap):

    base = image_tensor[0].numpy()

    base = np.clip(
        base,
        0,
        255
    ).astype(np.uint8)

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
            0,
            255
        )
    )

    return Image.fromarray(overlay)


# ============================================================
# 9. HEADER AND NAVIGATION
# ============================================================

header1, header2 = st.columns([2, 1])

with header1:

    st.markdown("""
    <div style="
    font-family:'Space Grotesk';
    font-size:29px;
    font-weight:700;
    color:#f0f4f0;">
    OSTEO<span style="color:#8fbea1">XAI</span>
    </div>

    <div style="
    color:#92aa9b;
    font-size:10px;
    letter-spacing:3px;
    font-weight:600;">
    BONE TUMOR CLASSIFICATION INTELLIGENCE
    </div>
    """, unsafe_allow_html=True)

with header2:

    page = st.radio(
        "Navigation",
        ["Home", "Analyze X-ray", "About"],
        horizontal=True,
        label_visibility="collapsed"
    )

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)


# ============================================================
# 10. HOME
# ============================================================

if page == "Home":

    left, right = st.columns(
        [1.15, 0.95],
        gap="large"
    )

    with left:

        st.markdown("""
        <div style="
        padding:28px 5px 20px 5px;">

        <div class="section-tag">
        AI-POWERED MEDICAL IMAGE RESEARCH
        </div>

        <div style="
        font-family:'Space Grotesk';
        font-size:clamp(37px,5vw,61px);
        line-height:1.12;
        font-weight:700;
        color:#eff4ef;
        margin-top:24px;">

        See Beyond<br>
        the <span style="color:#91bca1;">
        Image.</span>

        </div>

        <p style="
        font-size:15px;
        line-height:1.9;
        max-width:540px;
        margin-top:20px;">

        An explainable deep learning research prototype
        focused on three-class bone tumor classification.
        Explore Normal, Benign and Malignant bone X-ray
        categories through AI-based predictions and
        visual explanations.

        </p>

        <div style="
        display:flex;
        gap:9px;
        flex-wrap:wrap;
        margin-top:25px;">

        <span style="
        border:1px solid #55715f;
        color:#a9cdb6;
        padding:8px 13px;
        border-radius:7px;
        font-size:11px;">
        EFFICIENTNETB0
        </span>

        <span style="
        border:1px solid #55715f;
        color:#a9cdb6;
        padding:8px 13px;
        border-radius:7px;
        font-size:11px;">
        TRANSFER LEARNING
        </span>

        <span style="
        border:1px solid #55715f;
        color:#a9cdb6;
        padding:8px 13px;
        border-radius:7px;
        font-size:11px;">
        GRAD-CAM
        </span>

        </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Explore X-ray Analysis →"):
            st.session_state["navigate_analysis"] = True
            st.rerun()

    with right:

        visual(
            hero_illustration(),
            height=410
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-tag">01 / CLASSIFICATION FRAMEWORK</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Three-Class Classification")

    st.write(
        "Three image categories explored by the OsteoXAI model."
    )

    a, b, c = st.columns(3, gap="medium")

    with a:
        visual(class_illustration("Normal"), 280)

    with b:
        visual(class_illustration("Benign"), 280)

    with c:
        visual(class_illustration("Malignant"), 280)

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-tag">02 / INTELLIGENT ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.markdown("## From Image to Explanation")

    st.write(
        "A research workflow connecting image processing, "
        "deep learning and visual explainability."
    )

    workflow = st.columns(4, gap="medium")

    steps = [
        ("01", "Image Input",
         "Upload a bone X-ray image for analysis."),

        ("02", "AI Processing",
         "EfficientNetB0 extracts image features."),

        ("03", "Visual Explanation",
         "Grad-CAM produces an explanatory heatmap."),

        ("04", "Classification",
         "Explore the three model output categories.")
    ]

    for col, (num, title, description) in zip(
        workflow, steps
    ):

        with col:

            visual(
                f"""
                <div style="
                height:180px;
                background:linear-gradient(145deg,#26332e,#171e1c);
                border:1px solid #40564a;
                border-radius:14px;
                padding:22px;">

                <div style="
                font-size:11px;
                letter-spacing:3px;
                color:#8fbea1;
                font-weight:bold;">
                {num} / STEP
                </div>

                <div style="
                font-size:19px;
                font-weight:bold;
                color:#edf2ee;
                margin-top:23px;">
                {title}
                </div>

                <div style="
                color:#a9b8af;
                font-size:12px;
                line-height:1.7;
                margin-top:10px;">
                {description}
                </div>

                </div>
                """,
                200
            )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
    background:linear-gradient(110deg,#26372f,#19221e);
    border:1px solid #4b6656;
    border-radius:16px;
    padding:26px;">

    <div class="section-tag">03 / RESEARCH ARCHITECTURE</div>

    <div style="
    font-family:'Space Grotesk';
    font-size:23px;
    color:#e8f0e9;
    font-weight:700;
    margin-top:12px;">
    EfficientNetB0 + Transfer Learning
    </div>

    <p style="font-size:13px;">
    ImageNet-pretrained convolutional backbone,
    fine-tuning and a three-class classification head,
    complemented by Gradient-weighted Class Activation
    Mapping for visual explainability.
    </p>

    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 11. ANALYZE X-RAY
# ============================================================

elif page == "Analyze X-ray":

    st.markdown("## Bone X-ray Analysis")

    st.write(
        "Upload a bone X-ray image to explore classification "
        "scores and Grad-CAM visual explanations."
    )

    uploaded = st.file_uploader(
        "Select a bone X-ray image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:

        try:

            pil_image = Image.open(
                uploaded
            ).convert("RGB")

            st.markdown("### Uploaded Image")

            st.image(
                pil_image,
                use_container_width=True
            )

            if st.button("Run AI Analysis →"):

                with st.spinner(
                    "Processing image using EfficientNetB0..."
                ):

                    model = load_model()

                    input_tensor = prepare_image(
                        pil_image
                    )

                    scores = model.predict(
                        input_tensor,
                        verbose=0
                    )[0]

                    if len(scores) != len(CLASS_NAMES):
                        raise ValueError(
                            "Model output does not match the "
                            "three configured classes."
                        )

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

                st.markdown(
                    "## Classification Result"
                )

                st.markdown(
                    f"""
                    <div style="
                    background:linear-gradient(120deg,#26372f,#19221e);
                    border:1px solid #526b59;
                    border-radius:16px;
                    padding:25px;">

                    <div class="section-tag">
                    MODEL PREDICTION
                    </div>

                    <div style="
                    font-family:'Space Grotesk';
                    font-size:37px;
                    font-weight:700;
                    color:#e9f2eb;
                    margin-top:12px;">
                    {html.escape(predicted_class)}
                    </div>

                    <div style="
                    color:#a8b9ae;
                    font-size:13px;
                    margin-top:8px;">
                    Highest-scoring class from the research model.
                    </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("<br>", unsafe_allow_html=True)

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown(
                        "### Original X-ray"
                    )

                    st.image(
                        pil_image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown(
                        "### Grad-CAM Explanation"
                    )

                    st.image(
                        overlay,
                        use_container_width=True
                    )

                st.markdown("---")

                st.markdown(
                    "## Class Score Distribution"
                )

                for name, score in zip(
                    CLASS_NAMES,
                    scores
                ):

                    score = float(score)

                    st.write(
                        f"**{name}** — {score:.1%}"
                    )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

                max_score = float(
                    scores[predicted_index]
                )

                if max_score < LOW_SCORE_THRESHOLD:

                    st.warning(
                        "The highest model score is below "
                        "the provisional display threshold. "
                        "Interpret this output cautiously."
                    )

                st.markdown("<br>", unsafe_allow_html=True)

                st.markdown("""
                <div style="
                background:#202a27;
                border:1px solid #465a4d;
                border-radius:14px;
                padding:22px;">

                <div class="section-tag">
                EXPLAINABLE AI
                </div>

                <h3>Understanding Grad-CAM</h3>

                <p style="font-size:13px;">
                Grad-CAM highlights image regions that
                contribute to the selected class score.
                It offers an exploratory interpretation
                of the model's visual attention, not proof
                of a clinically meaningful tumour region.
                </p>

                </div>
                """, unsafe_allow_html=True)

        except Exception as exc:

            st.error(
                f"Analysis failed: {exc}"
            )

            st.exception(exc)


# ============================================================
# 12. ABOUT
# ============================================================

elif page == "About":

    st.markdown("## About OsteoXAI")

    visual(
        """
        <div style="
        background:linear-gradient(120deg,#26372f,#161e1b);
        border:1px solid #506957;
        border-radius:18px;
        padding:35px;">

        <div style="
        color:#91bea2;
        letter-spacing:3px;
        font-size:11px;">
        EXPLAINABLE MEDICAL IMAGE RESEARCH
        </div>

        <div style="
        font-size:38px;
        font-weight:bold;
        color:#edf2ee;
        margin-top:18px;">
        Osteo<span style="color:#91bea2">XAI</span>
        </div>

        <p style="font-size:14px;line-height:1.9;">
        A deep learning research prototype focused on
        three-class bone X-ray image classification:
        Normal, Benign and Malignant.
        </p>

        </div>
        """,
        230
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Technical Overview")

    details = [
        ("Architecture", "EfficientNetB0"),
        ("Learning Strategy", "Transfer Learning + Fine-Tuning"),
        ("Input Resolution", "224 × 224"),
        ("Classification", "Three Classes"),
        ("Explainability", "Grad-CAM"),
    ]

    for key, value in details:

        st.markdown(
            f"**{key}:** {value}"
        )

    st.markdown("---")

    st.markdown("### Research Disclaimer")

    st.write(
        "OsteoXAI is an educational and research-oriented "
        "deep learning prototype. Its predictions and visual "
        "explanations are experimental and have not been "
        "clinically validated. It must not be used for "
        "diagnosis, screening, treatment selection or "
        "clinical decision-making."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown("<br><hr>", unsafe_allow_html=True)

visual(
    """
    <div style="
    text-align:center;
    padding:14px;">

    <div style="
    font-family:Arial;
    font-size:23px;
    font-weight:bold;
    color:#e8f0e9;">
    OSTEO<span style="color:#91bea1">XAI</span>
    </div>

    <div style="
    font-size:10px;
    letter-spacing:2px;
    color:#91ad9b;
    margin-top:9px;">
    BONE TUMOR CLASSIFICATION · EXPLAINABLE AI
    </div>

    <div style="
    font-size:11px;
    color:#87978d;
    margin-top:15px;">
    Academic Research Prototype · Not for Clinical Use
    </div>

    </div>
    """,
    115
)


