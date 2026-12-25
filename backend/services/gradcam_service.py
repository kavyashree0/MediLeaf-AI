"""
MediLeaf AI — Grad-CAM Service
================================
Exact three-path Grad-CAM implementation extracted from app.py.
No logic has been changed. Only the return value is extended to
also produce a base64-encoded overlay PNG for the API response.

Verified layer targets (from app.py):
  Custom CNN    — layer walk strategy, target "conv2d_3"
  MobileNetV2   — base "mobilenetv2_1.00_224", target "Conv_1"
  EfficientNetB0— base "efficientnetb0",        target "top_conv"

The raw heatmap is a 2-D float32 array normalised to [0, 1].
Spatial dimensions depend on the target layer's output map size.
Resizing to the display image size is done during overlay rendering.
"""

import io
import base64
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image

from backend.config import (
    GRADCAM_CUSTOM_CNN_TARGET_LAYER,
    GRADCAM_MOBILENETV2_BASE_NAME,
    GRADCAM_MOBILENETV2_TARGET_LAYER,
    GRADCAM_EFFICIENTNETB0_BASE_NAME,
    GRADCAM_EFFICIENTNETB0_TARGET_LAYER,
    CLASS_NAMES,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Core Grad-CAM — verbatim from app.py
# --------------------------------------------------

def generate_gradcam(
    model: tf.keras.Model,
    model_name: str,
    image_batch: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for the given model and class.

    Parameters
    ----------
    model       : loaded Keras model (compile=False)
    model_name  : "Custom CNN" | "MobileNetV2" | "EfficientNetB0"
    image_batch : np.ndarray  shape (1, 224, 224, 3), float32, [0–255]
    class_index : int         0–7

    Returns
    -------
    cam : np.ndarray  2-D float32, values in [0.0, 1.0]
    """

    # ---- Path A: Custom CNN (layer walk, manual tape) ----
    if model_name == "Custom CNN":
        target_layer = GRADCAM_CUSTOM_CNN_TARGET_LAYER

        with tf.GradientTape() as tape:
            x = tf.convert_to_tensor(image_batch)
            conv_outputs = None

            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)
                if layer.name == target_layer:
                    conv_outputs = x

            predictions = x
            score = predictions[:, class_index]

    # ---- Path B: MobileNetV2 / Path C: EfficientNetB0 ----
    else:
        if model_name == "MobileNetV2":
            base_name    = GRADCAM_MOBILENETV2_BASE_NAME
            target_layer = GRADCAM_MOBILENETV2_TARGET_LAYER
        else:
            base_name    = GRADCAM_EFFICIENTNETB0_BASE_NAME
            target_layer = GRADCAM_EFFICIENTNETB0_TARGET_LAYER

        base = model.get_layer(base_name)

        base_index = next(
            i for i, layer in enumerate(model.layers)
            if layer.name == base_name
        )

        with tf.GradientTape() as tape:
            x = tf.convert_to_tensor(image_batch)

            for layer in model.layers[:base_index]:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)

            grad_model = tf.keras.Model(
                inputs=base.input,
                outputs=[
                    base.get_layer(target_layer).output,
                    base.output,
                ]
            )

            conv_outputs, x = grad_model(x, training=False)

            for layer in model.layers[base_index + 1:]:
                x = layer(x, training=False)

            predictions = x
            score = predictions[:, class_index]

    # ---- Shared post-processing (all three paths) ----
    gradients = tape.gradient(score, conv_outputs)

    if gradients is None:
        raise ValueError(
            f"Gradients could not be calculated for model '{model_name}'. "
            f"Check that target layer '{target_layer}' exists and that "
            f"conv_outputs was captured inside the GradientTape context."
        )

    # Global Average Pooling over spatial dims → per-channel weights
    weights = tf.reduce_mean(gradients, axis=(1, 2))

    # Weighted sum of feature maps
    cam = tf.reduce_sum(
        conv_outputs * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    cam = tf.nn.relu(cam)
    cam = cam[0].numpy()
    cam = cam - np.min(cam)

    if np.max(cam) > 0:
        cam = cam / np.max(cam)

    logger.debug(
        "Grad-CAM generated for '%s', class %d ('%s'), heatmap shape %s.",
        model_name, class_index, CLASS_NAMES[class_index], cam.shape
    )

    return cam   # 2-D float32 array, [0.0, 1.0]


# --------------------------------------------------
# Overlay renderer — produces base64 PNG for API
# --------------------------------------------------

def render_gradcam_overlay(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    predicted_class: str,
) -> str:
    """
    Overlay the Grad-CAM heatmap on the original image and return
    a base64-encoded PNG string.

    Parameters
    ----------
    original_image  : np.ndarray  shape (224, 224, 3), uint8 [0–255]
    heatmap         : np.ndarray  2-D float32 [0.0, 1.0]
    predicted_class : str         e.g. "Anthracnose"

    Returns
    -------
    str : base64-encoded PNG (no data-URI prefix)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(original_image.astype("uint8"))
    axes[0].set_title("Original Leaf Image")
    axes[0].axis("off")

    axes[1].imshow(original_image.astype("uint8"))
    axes[1].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        extent=(
            0,
            original_image.shape[1],
            original_image.shape[0],
            0,
        )
    )
    axes[1].set_title(f"Grad-CAM: {predicted_class}")
    axes[1].axis("off")

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")
