"""
MediLeaf AI — Prediction Service
==================================
Exact preprocessing and prediction logic extracted from app.py.

CRITICAL — Preprocessing contract (verified from app.py):
  - Open with PIL, convert to RGB
  - Resize to 224 × 224
  - Cast to float32
  - Expand dims to (1, 224, 224, 3)
  - NO normalisation — raw pixel values [0.0, 255.0]
  - Same pipeline applied to ALL three models

This must never be changed without retraining the models.
"""

import io
import logging
import numpy as np

from PIL import Image
from backend.config import CLASS_NAMES, IMAGE_SIZE

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

def preprocess_image(file_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    """
    Preprocess raw image bytes into a model-ready batch.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes from an uploaded image file.

    Returns
    -------
    image : PIL.Image.Image
        Resized PIL image (224 × 224, RGB) — for display purposes.
    image_batch : np.ndarray
        Shape (1, 224, 224, 3), dtype float32, values [0.0–255.0].
        Ready to pass directly to model.predict().
    """
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image = image.resize(IMAGE_SIZE)                        # (224, 224)
    image_array = np.array(image).astype("float32")        # NO /255 — raw pixels
    image_batch = np.expand_dims(image_array, axis=0)      # (1, 224, 224, 3)
    return image, image_batch


# --------------------------------------------------
# Prediction — single model
# --------------------------------------------------

def predict_single(
    model,
    image_batch: np.ndarray,
    model_name: str,
) -> dict:
    """
    Run inference with one model and return structured results.

    Parameters
    ----------
    model : tf.keras.Model
    image_batch : np.ndarray  shape (1, 224, 224, 3) float32
    model_name : str          display name, e.g. "MobileNetV2"

    Returns
    -------
    dict with keys:
        model_name       str
        predicted_class  str
        class_index      int
        confidence       float   percentage (0–100), from app.py formula
        probabilities    list[float]
    """
    probabilities = model.predict(image_batch, verbose=0)[0]  # shape (8,)
    predicted_index = int(np.argmax(probabilities))

    return {
        "model_name":      model_name,
        "predicted_class": CLASS_NAMES[predicted_index],
        "class_index":     predicted_index,
        # Exact formula from app.py: probabilities[index] * 100
        "confidence":      float(probabilities[predicted_index] * 100),
        "probabilities":   probabilities.tolist(),
    }


# --------------------------------------------------
# Prediction — all three models
# --------------------------------------------------

def predict_all(
    models: dict,
    image_batch: np.ndarray,
) -> dict[str, dict]:
    """
    Run inference with all three models.

    Parameters
    ----------
    models : dict[str, tf.keras.Model]
    image_batch : np.ndarray  shape (1, 224, 224, 3) float32

    Returns
    -------
    dict[model_name, result_dict]
        Each result_dict matches the structure returned by predict_single().
    """
    results: dict[str, dict] = {}

    for name, model in models.items():
        logger.debug("Running prediction with model '%s'.", name)
        results[name] = predict_single(model, image_batch, name)

    return results
