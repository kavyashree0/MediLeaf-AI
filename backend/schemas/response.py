"""
MediLeaf AI — Pydantic Response Schemas
========================================
All response models used by the FastAPI routes.
Keeps API contracts explicit and auto-documents via /docs.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# --------------------------------------------------
# Health / status
# --------------------------------------------------

class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")
    models_loaded: bool = Field(..., example=True)
    models_available: list[str] = Field(
        ...,
        example=["Custom CNN", "MobileNetV2", "EfficientNetB0"]
    )
    message: str = Field(..., example="MediLeaf AI backend is running.")


class RootResponse(BaseModel):
    name: str = Field(..., example="MediLeaf AI")
    version: str = Field(..., example="1.0.0")
    description: str = Field(
        ...,
        example="Explainable Deep Learning Mango Leaf Disease Classification API"
    )
    docs_url: str = Field(..., example="/docs")


# --------------------------------------------------
# Models listing
# --------------------------------------------------

class ModelInfo(BaseModel):
    name: str = Field(..., example="Custom CNN")
    filename: str = Field(..., example="custom_cnn_retrained_best.keras")
    accuracy: float = Field(..., example=0.994975)
    macro_f1: float = Field(..., example=0.994999)


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    class_names: list[str] = Field(
        ...,
        example=[
            "Anthracnose", "Bacterial Canker", "Cutting Weevil", "Die Back",
            "Gall Midge", "Healthy", "Powdery Mildew", "Sooty Mould"
        ]
    )
    num_classes: int = Field(..., example=8)


# --------------------------------------------------
# Single-model prediction
# --------------------------------------------------

class PredictionResult(BaseModel):
    model_name: str = Field(..., example="MobileNetV2")
    predicted_class: str = Field(..., example="Anthracnose")
    class_index: int = Field(..., example=0)
    confidence: float = Field(
        ...,
        description="Predicted class probability as a percentage (0–100).",
        example=97.43
    )
    probabilities: list[float] = Field(
        ...,
        description="Softmax probability for each of the 8 classes.",
        example=[0.97, 0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01]
    )


class PredictResponse(BaseModel):
    result: PredictionResult


# --------------------------------------------------
# All-model comparison (POST /predict-all)
# --------------------------------------------------

class AllModelsResponse(BaseModel):
    results: dict[str, PredictionResult] = Field(
        ...,
        description="Prediction result keyed by model display name."
    )
    agreement: bool = Field(
        ...,
        description="True when all three models predict the same class.",
        example=True
    )
    predicted_classes: list[str] = Field(
        ...,
        description="Predicted class from each model in order.",
        example=["Anthracnose", "Anthracnose", "Anthracnose"]
    )


# --------------------------------------------------
# Grad-CAM explanation (POST /explain/gradcam)
# --------------------------------------------------

class GradcamResponse(BaseModel):
    model_name: str = Field(..., example="EfficientNetB0")
    predicted_class: str = Field(..., example="Anthracnose")
    class_index: int = Field(..., example=0)
    heatmap_base64: str = Field(
        ...,
        description=(
            "Base64-encoded PNG of the Grad-CAM overlay "
            "(original image + heatmap). Decode and display directly."
        )
    )
    heatmap_shape: list[int] = Field(
        ...,
        description="Spatial shape of the raw heatmap array [height, width].",
        example=[7, 7]
    )


# --------------------------------------------------
# SHAP explanation (POST /explain/shap)
# --------------------------------------------------

class ShapResponse(BaseModel):
    model_name: str = Field(..., example="Custom CNN")
    predicted_class: str = Field(..., example="Anthracnose")
    class_index: int = Field(..., example=0)
    shap_image_base64: str = Field(
        ...,
        description=(
            "Base64-encoded PNG of the SHAP image_plot output. "
            "Decode and display directly."
        )
    )


# --------------------------------------------------
# Shared error response
# --------------------------------------------------

class ErrorResponse(BaseModel):
    detail: str = Field(..., example="Model file not found.")
    error_type: Optional[str] = Field(None, example="FileNotFoundError")
