"""
MediLeaf AI — SHAP Service
============================
Exact SHAP implementation extracted from app.py.
No logic has been changed. The render function is added to produce
a base64-encoded PNG from shap.image_plot for the API response.

Verified implementation details (from app.py):
  - shap.GradientExplainer (NOT DeepExplainer)
  - Background file: shap_background_images.npy, shape (10, 224, 224, 3)
  - Background sliced to [:2] at runtime for speed
  - nsamples=5 for shap_values()
  - select_shap_class handles both list and array SHAP output formats
"""

import io
import os
import base64
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import shap
import tensorflow as tf

from backend.config import (
    SHAP_DIR,
    SHAP_BACKGROUND_FILE,
    SHAP_BACKGROUND_SAMPLES,
    SHAP_NSAMPLES,
    CLASS_NAMES,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Background loader — verbatim from app.py
# --------------------------------------------------

def load_background(shap_dir: str = SHAP_DIR) -> np.ndarray:
    """
    Load SHAP background images from disk.

    Parameters
    ----------
    shap_dir : str  path to the shap/ directory (default: from config)

    Returns
    -------
    np.ndarray  shape (10, 224, 224, 3), dtype float32
    """
    path = os.path.join(shap_dir, SHAP_BACKGROUND_FILE)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"SHAP background images not found at: {path}\n"
            f"Ensure SHAP_DIR points to the shap/ folder containing "
            f"'{SHAP_BACKGROUND_FILE}'."
        )

    background = np.load(path).astype("float32")
    logger.debug("SHAP background loaded: shape %s.", background.shape)
    return background


# --------------------------------------------------
# SHAP generation — verbatim from app.py
# --------------------------------------------------

def generate_shap(
    model: tf.keras.Model,
    image_batch: np.ndarray,
) -> object:
    """
    Compute SHAP values using GradientExplainer.

    Parameters
    ----------
    model       : loaded Keras model (compile=False)
    image_batch : np.ndarray  shape (1, 224, 224, 3), float32, [0–255]

    Returns
    -------
    shap_values : list[np.ndarray] or np.ndarray
        Raw output from explainer.shap_values().
        Format depends on SHAP version; pass to select_shap_class().
    """
    background = load_background()

    # Slice to first SHAP_BACKGROUND_SAMPLES (=2) for speed — from app.py
    background = background[:SHAP_BACKGROUND_SAMPLES]

    explainer = shap.GradientExplainer(model, background)

    shap_values = explainer.shap_values(
        image_batch,
        nsamples=SHAP_NSAMPLES,
    )

    logger.debug(
        "SHAP values computed. Type: %s.",
        type(shap_values).__name__
    )

    return shap_values


# --------------------------------------------------
# Class selector — verbatim from app.py
# --------------------------------------------------

def select_shap_class(
    shap_values: object,
    class_index: int,
) -> np.ndarray:
    """
    Extract the SHAP array for a specific class from the raw output.
    Handles both list format (older SHAP) and array format (newer SHAP).

    Parameters
    ----------
    shap_values : raw output from generate_shap()
    class_index : int  0–7

    Returns
    -------
    np.ndarray  shape (1, 224, 224, 3)
    """

    # Some SHAP versions return a list per class
    if isinstance(shap_values, list):
        if len(shap_values) > class_index:
            selected = shap_values[class_index]
        else:
            selected = shap_values[0]
    else:
        selected = shap_values

    selected = np.asarray(selected)

    # Handle multi-output array format: (N, H, W, C, classes)
    if selected.ndim == 5:
        if selected.shape[-1] == len(CLASS_NAMES):
            selected = selected[..., class_index]
        elif selected.shape[0] == len(CLASS_NAMES):
            selected = selected[class_index]

    # Remove a single output dimension if present
    if selected.ndim == 5 and selected.shape[-1] == 1:
        selected = selected[..., 0]

    if selected.ndim != 4:
        raise ValueError(
            f"Unexpected SHAP output shape after selection: {selected.shape}. "
            f"Expected 4-D array (N, H, W, C)."
        )

    logger.debug("SHAP class %d selected, shape: %s.", class_index, selected.shape)
    return selected


# --------------------------------------------------
# Renderer — produces base64 PNG for API
# --------------------------------------------------

def render_shap_plot(
    shap_values_selected: np.ndarray,
    image_batch: np.ndarray,
) -> str:
    """
    Render shap.image_plot to a base64-encoded PNG string.

    Parameters
    ----------
    shap_values_selected : np.ndarray  shape (1, 224, 224, 3)
    image_batch          : np.ndarray  shape (1, 224, 224, 3), float32

    Returns
    -------
    str : base64-encoded PNG (no data-URI prefix)
    """
    # Create a figure context; shap.image_plot uses plt.gcf() internally
    plt.figure(figsize=(9, 6))

    shap.image_plot(
        [shap_values_selected],
        image_batch,
        show=False,
    )

    fig = plt.gcf()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close("all")
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")
