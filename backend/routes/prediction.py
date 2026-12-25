"""
MediLeaf AI — Prediction Routes
=================================
GET  /models        — list available models with locked metrics
POST /predict       — single-model prediction
POST /predict-all   — all three models in one call
"""

import logging
from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from backend.schemas.response import (
    ModelsResponse,
    ModelInfo,
    PredictResponse,
    PredictionResult,
    AllModelsResponse,
)
from backend.services.model_service import model_service
from backend.services.prediction_service import preprocess_image, predict_all, predict_single
from backend.config import CLASS_NAMES, MODEL_FILES, MODEL_METRICS, NUM_CLASSES

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction"])

# Accepted MIME types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB = 10


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def _validate_image(file: UploadFile) -> None:
    """Raise HTTPException 400 if the upload is not a supported image."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{file.content_type}'. "
                f"Accepted types: JPEG, PNG."
            ),
        )


def _build_prediction_result(raw: dict) -> PredictionResult:
    return PredictionResult(
        model_name=raw["model_name"],
        predicted_class=raw["predicted_class"],
        class_index=raw["class_index"],
        confidence=raw["confidence"],
        probabilities=raw["probabilities"],
    )


# --------------------------------------------------
# GET /models
# --------------------------------------------------

@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List available models and locked test metrics",
)
async def list_models() -> ModelsResponse:
    """
    Return the three available models with their display names,
    filenames and locked test metrics from the original evaluation.
    """
    models_info = []
    for name, filename in MODEL_FILES.items():
        metrics = MODEL_METRICS[name]
        models_info.append(
            ModelInfo(
                name=name,
                filename=filename,
                accuracy=metrics["accuracy"],
                macro_f1=metrics["macro_f1"],
            )
        )

    return ModelsResponse(
        models=models_info,
        class_names=CLASS_NAMES,
        num_classes=NUM_CLASSES,
    )


# --------------------------------------------------
# POST /predict
# --------------------------------------------------

@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Run prediction with a single selected model",
)
async def predict(
    file: UploadFile = File(..., description="Mango leaf image (JPEG or PNG)"),
    model_name: str  = Form(..., description="Model name: Custom CNN | MobileNetV2 | EfficientNetB0"),
) -> PredictResponse:
    """
    Accept a mango leaf image and a model name.
    Return the predicted disease class and confidence score.

    - Image is preprocessed to 224×224 RGB float32 [0–255] (no normalisation).
    - Confidence is the predicted class probability expressed as a percentage.
    """
    _validate_image(file)

    if model_name not in MODEL_FILES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model '{model_name}'. "
                f"Available: {list(MODEL_FILES.keys())}"
            ),
        )

    if not model_service.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. The backend may still be starting up.",
        )

    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        _, image_batch = preprocess_image(file_bytes)
    except Exception as exc:
        logger.exception("Image preprocessing failed.")
        raise HTTPException(
            status_code=422,
            detail=f"Could not process image: {exc}",
        ) from exc

    try:
        model = model_service.get_model(model_name)
        raw = predict_single(model, image_batch, model_name)
    except Exception as exc:
        logger.exception("Prediction failed for model '%s'.", model_name)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {exc}",
        ) from exc

    return PredictResponse(result=_build_prediction_result(raw))


# --------------------------------------------------
# POST /predict-all
# --------------------------------------------------

@router.post(
    "/predict-all",
    response_model=AllModelsResponse,
    summary="Run prediction with all three models simultaneously",
)
async def predict_all_models(
    file: UploadFile = File(..., description="Mango leaf image (JPEG or PNG)"),
) -> AllModelsResponse:
    """
    Run all three models on the uploaded image and return
    individual predictions plus model agreement information.
    """
    _validate_image(file)

    if not model_service.is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. The backend may still be starting up.",
        )

    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        _, image_batch = preprocess_image(file_bytes)
    except Exception as exc:
        logger.exception("Image preprocessing failed.")
        raise HTTPException(
            status_code=422,
            detail=f"Could not process image: {exc}",
        ) from exc

    try:
        all_raw = predict_all(model_service.get_all(), image_batch)
    except Exception as exc:
        logger.exception("Multi-model prediction failed.")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {exc}",
        ) from exc

    results = {
        name: _build_prediction_result(raw)
        for name, raw in all_raw.items()
    }

    predicted_classes = [r.predicted_class for r in results.values()]
    agreement = len(set(predicted_classes)) == 1

    return AllModelsResponse(
        results=results,
        agreement=agreement,
        predicted_classes=predicted_classes,
    )
