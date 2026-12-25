"""
MediLeaf AI — Explanation Routes
==================================
POST /explain/gradcam   — Grad-CAM heatmap overlay
POST /explain/shap      — SHAP feature contribution plot
"""

import logging
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from backend.schemas.response import GradcamResponse, ShapResponse
from backend.services.model_service import model_service
from backend.services.prediction_service import preprocess_image, predict_single
from backend.services.gradcam_service import generate_gradcam, render_gradcam_overlay
from backend.services.shap_service import generate_shap, select_shap_class, render_shap_plot
from backend.config import CLASS_NAMES, MODEL_FILES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/explain", tags=["Explanation"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB = 10


def _validate_image(file: UploadFile) -> None:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{file.content_type}'. "
                f"Accepted types: JPEG, PNG."
            ),
        )


def _validate_model(model_name: str) -> None:
    if model_name not in MODEL_FILES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model '{model_name}'. "
                f"Available: {list(MODEL_FILES.keys())}"
            ),
        )


def _check_models_loaded() -> None:
    if not model_service.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. The backend may still be starting up.",
        )


async def _read_and_preprocess(file: UploadFile) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Read upload, validate size, preprocess. Returns (file_bytes, image_array, image_batch)."""
    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        image_pil, image_batch = preprocess_image(file_bytes)
        image_array = np.array(image_pil).astype("uint8")
    except Exception as exc:
        logger.exception("Image preprocessing failed.")
        raise HTTPException(
            status_code=422,
            detail=f"Could not process image: {exc}",
        ) from exc

    return file_bytes, image_array, image_batch


# --------------------------------------------------
# POST /explain/gradcam
# --------------------------------------------------

@router.post(
    "/gradcam",
    response_model=GradcamResponse,
    summary="Generate Grad-CAM heatmap overlay for a selected model",
)
async def explain_gradcam(
    file: UploadFile = File(..., description="Mango leaf image (JPEG or PNG)"),
    model_name: str  = Form(..., description="Model name: Custom CNN | MobileNetV2 | EfficientNetB0"),
) -> GradcamResponse:
    """
    Generate a Grad-CAM activation heatmap for the predicted class.

    Returns a base64-encoded PNG showing the original image alongside
    the Grad-CAM overlay. Decode and display directly in the frontend.

    The class used for Grad-CAM is determined by running inference
    first, then computing gradients with respect to the predicted class.
    """
    _validate_image(file)
    _validate_model(model_name)
    _check_models_loaded()

    _, image_array, image_batch = await _read_and_preprocess(file)

    model = model_service.get_model(model_name)

    # Run inference to get predicted class
    try:
        raw = predict_single(model, image_batch, model_name)
    except Exception as exc:
        logger.exception("Inference step failed before Grad-CAM.")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    class_index     = raw["class_index"]
    predicted_class = raw["predicted_class"]

    # Generate heatmap
    try:
        heatmap = generate_gradcam(model, model_name, image_batch, class_index)
    except ValueError as exc:
        logger.exception("Grad-CAM gradient computation failed.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Grad-CAM generation failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Grad-CAM error: {exc}",
        ) from exc

    # Render overlay to base64 PNG
    try:
        overlay_b64 = render_gradcam_overlay(image_array, heatmap, predicted_class)
    except Exception as exc:
        logger.exception("Grad-CAM overlay rendering failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Rendering error: {exc}",
        ) from exc

    return GradcamResponse(
        model_name=model_name,
        predicted_class=predicted_class,
        class_index=class_index,
        heatmap_base64=overlay_b64,
        heatmap_shape=list(heatmap.shape),
    )


# --------------------------------------------------
# POST /explain/shap
# --------------------------------------------------

@router.post(
    "/shap",
    response_model=ShapResponse,
    summary="Generate SHAP feature contribution explanation for a selected model",
)
async def explain_shap(
    file: UploadFile = File(..., description="Mango leaf image (JPEG or PNG)"),
    model_name: str  = Form(..., description="Model name: Custom CNN | MobileNetV2 | EfficientNetB0"),
) -> ShapResponse:
    """
    Compute SHAP values using GradientExplainer and return a rendered
    shap.image_plot as a base64-encoded PNG.

    Uses 2 background reference images and 5 integration samples
    (preserved from app.py for speed and consistency).

    Note: SHAP computation is slow (~10–30 s depending on hardware).
    """
    _validate_image(file)
    _validate_model(model_name)
    _check_models_loaded()

    _, _, image_batch = await _read_and_preprocess(file)

    model = model_service.get_model(model_name)

    # Run inference to get predicted class index
    try:
        raw = predict_single(model, image_batch, model_name)
    except Exception as exc:
        logger.exception("Inference step failed before SHAP.")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    class_index     = raw["class_index"]
    predicted_class = raw["predicted_class"]

    # Compute SHAP values
    try:
        shap_values = generate_shap(model, image_batch)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("SHAP computation failed.")
        raise HTTPException(
            status_code=500,
            detail=f"SHAP error: {exc}",
        ) from exc

    # Select values for predicted class
    try:
        selected = select_shap_class(shap_values, class_index)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Render to base64 PNG
    try:
        shap_b64 = render_shap_plot(selected, image_batch)
    except Exception as exc:
        logger.exception("SHAP plot rendering failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Rendering error: {exc}",
        ) from exc

    return ShapResponse(
        model_name=model_name,
        predicted_class=predicted_class,
        class_index=class_index,
        shap_image_base64=shap_b64,
    )
