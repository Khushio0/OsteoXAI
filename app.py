import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from pathlib import Path

st.set_page_config(
    page_title="OsteoXAI | Bone X-ray Classifier",
    page_icon="🦴",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "osteoxai_best.keras"
CLASS_NAMES = ["Normal", "Benign", "Malignant"]
IMAGE_SIZE = 224
LOW_SCORE_THRESHOLD = 0.60  # Demo threshold only; calibrate on validation data.

st.title("🦴 OsteoXAI")
st.subheader("Explainable three-class bone X-ray image classification")
st.caption(
    "Research prototype using ImageNet-pretrained EfficientNetB0. "
    "Not intended for diagnosis or clinical decision-making."
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Place osteoxai_best.keras in the project root."
        )
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def prepare_image(pil_image):
    """Keep the same 224x224 aspect-ratio-preserving preprocessing as training."""
    image = pil_image.convert("RGB")
    arr = np.asarray(image)
    tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
    tensor = tf.image.resize_with_pad(tensor, IMAGE_SIZE, IMAGE_SIZE)
    # Do not divide by 255: Keras EfficientNet includes its own input rescaling.
    return tf.expand_dims(tensor, axis=0)

def find_backbone(model):
    # Find the nested EfficientNet model rather than assuming its layer name.
    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and ("efficientnet" in layer.name.lower() or "efficientnet" in layer.__class__.__name__.lower())
    ]
    if not candidates:
        candidates = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
    if not candidates:
        raise ValueError(
            "Could not find the nested EfficientNet backbone. "
            "Inspect model.summary() and update find_backbone()."
        )
    return candidates[0]

def make_gradcam(model, image_batch, class_index):
    """
    Grad-CAM for a model with a nested EfficientNet backbone followed by a
    classification head. Replays the outer model layers so gradients flow
    from the selected class score to the backbone's final convolutional map.
    """
    backbone = find_backbone(model)
    conv_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not conv_layers:
        raise ValueError("No Conv2D layer found inside the backbone.")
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
                conv_outputs, x = feature_model(x, training=False)
            else:
                x = layer(x, training=False)

        predictions = x
        class_score = predictions[:, class_index]

    if conv_outputs is None:
        raise ValueError("Grad-CAM could not access the backbone feature map.")

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise ValueError("Gradients were not computed. Check model architecture.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    feature_map = conv_outputs[0]
    heatmap = tf.reduce_sum(feature_map * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()

def overlay_heatmap(image_tensor, heatmap, alpha=0.38):
    base = image_tensor[0].numpy().astype(np.float32)
    base = np.clip(base, 0, 255).astype(np.uint8)

    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (base.shape[1], base.shape[0]), Image.Resampling.BILINEAR
    )
    colored = cm.get_cmap("jet")(np.asarray(heatmap_img) / 255.0)[..., :3]
    colored = np.uint8(255 * colored)

    overlay = np.uint8(
        np.clip((1 - alpha) * base + alpha * colored, 0, 255)
    )
    return Image.fromarray(overlay)

uploaded = st.file_uploader(
    "Upload a bone X-ray image",
    type=["jpg", "jpeg", "png"]
)

with st.expander("How to interpret this prototype"):
    st.write(
        "- The predicted class is the model's highest-scoring class.\n"
        "- Softmax scores are model outputs, not clinically calibrated probabilities.\n"
        "- The low-score flag uses a provisional 0.60 threshold and is not a validated uncertainty estimate.\n"
        "- Grad-CAM highlights image regions that influenced the selected class score; it does not prove that the model used clinically meaningful features."
    )

if uploaded is not None:
    try:
        pil_image = Image.open(uploaded).convert("RGB")
        input_tensor = prepare_image(pil_image)
        model = load_model()

        with st.spinner("Analyzing image..."):
            scores = model.predict(input_tensor, verbose=0)[0]
            predicted_index = int(np.argmax(scores))
            predicted_class = CLASS_NAMES[predicted_index]
            heatmap = make_gradcam(model, input_tensor, predicted_index)
            overlay = overlay_heatmap(input_tensor, heatmap)

        left, right = st.columns(2)
        with left:
            st.markdown("#### Uploaded X-ray")
            st.image(pil_image, use_container_width=True)
        with right:
            st.markdown("#### Grad-CAM explanation")
            st.image(overlay, use_container_width=True)

        st.markdown("---")
        st.markdown("### Prediction")
        st.metric("Predicted class", predicted_class)
        max_score = float(scores[predicted_index])
        if max_score < LOW_SCORE_THRESHOLD:
            st.warning(
                f"Low model score ({max_score:.1%}). The prediction is uncertain. "
                "This threshold is provisional, not clinically validated."
            )
        else:
            st.info(
                f"Highest model score: {max_score:.1%}. "
                "This is not a calibrated diagnostic confidence."
            )

        st.markdown("### Class scores")
        for name, score in zip(CLASS_NAMES, scores):
            st.write(f"**{name}: {float(score):.1%}**")
            st.progress(float(score))

    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
        st.exception(exc)

st.markdown("---")
st.caption(
    "OsteoXAI is an educational/research demonstration. "
    "It must not be used to diagnose, screen, triage, or guide treatment."
)
