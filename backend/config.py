"""
MediLeaf AI — Backend Configuration
====================================
All constants are sourced directly from app.py.
Paths are overridable via environment variables or a .env file
so the backend works both in Google Colab (Drive paths) and
in a local development environment.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# Project directory paths
# --------------------------------------------------

# Base project directory.
# Override with PROJECT_DIR env var for local development.
PROJECT_DIR: str = os.getenv(
    "PROJECT_DIR",
    "/content/drive/MyDrive/MediLeaf_AI"
)

MODEL_DIR: str = os.getenv(
    "MODEL_DIR",
    os.path.join(PROJECT_DIR, "models_retrained")
)

SHAP_DIR: str = os.getenv(
    "SHAP_DIR",
    os.path.join(PROJECT_DIR, "shap")
)

GRADCAM_DIR: str = os.getenv(
    "GRADCAM_DIR",
    os.path.join(PROJECT_DIR, "gradcam")
)

# --------------------------------------------------
# Hugging Face Hub — model file storage for Render
# --------------------------------------------------

# HF repo containing the trained .keras files and shap .npy file.
# Set this in Render's environment variables.
# Example: "kavyashree0/medileaf-models"
HF_REPO_ID: str = os.getenv("HF_REPO_ID", "")

# Optional HF token — only needed for private repositories.
HF_TOKEN: str = os.getenv("HF_TOKEN", "")

# Local directory where downloaded model files are cached.
# On Render: /tmp/medileaf_models (ephemeral, re-downloaded each deploy)
# On Colab / local: set MODEL_DIR directly instead.
MODEL_CACHE_DIR: str = os.getenv("MODEL_CACHE_DIR", "/tmp/medileaf_models")

# --------------------------------------------------
# API server settings
# --------------------------------------------------

API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# --------------------------------------------------
# Class names — exact order from app.py, never change
# --------------------------------------------------

CLASS_NAMES: list[str] = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould",
]

NUM_CLASSES: int = len(CLASS_NAMES)

# --------------------------------------------------
# Model filenames — exact names from models_retrained/
# --------------------------------------------------

MODEL_FILES: dict[str, str] = {
    "Custom CNN":      "custom_cnn_retrained_best.keras",
    "MobileNetV2":     "mobilenetv2_retrained_final.keras",
    "EfficientNetB0":  "efficientnetb0_retrained_final.keras",
}

# --------------------------------------------------
# Grad-CAM layer configuration — verified from app.py
# --------------------------------------------------

# Custom CNN: layer walk strategy, target layer by name
GRADCAM_CUSTOM_CNN_TARGET_LAYER: str = "conv2d_3"

# MobileNetV2: base sub-model name + target conv layer
GRADCAM_MOBILENETV2_BASE_NAME: str = "mobilenetv2_1.00_224"
GRADCAM_MOBILENETV2_TARGET_LAYER: str = "Conv_1"

# EfficientNetB0: base sub-model name + target conv layer
GRADCAM_EFFICIENTNETB0_BASE_NAME: str = "efficientnetb0"
GRADCAM_EFFICIENTNETB0_TARGET_LAYER: str = "top_conv"

# --------------------------------------------------
# SHAP configuration — verified from app.py
# --------------------------------------------------

SHAP_BACKGROUND_FILE: str = "shap_background_images.npy"

# Number of background samples used at inference time.
# app.py slices background[:2] for speed; must stay at 2.
SHAP_BACKGROUND_SAMPLES: int = 2

# Integration samples for GradientExplainer.shap_values()
SHAP_NSAMPLES: int = 5

# --------------------------------------------------
# Image preprocessing — verified from app.py
# --------------------------------------------------

IMAGE_SIZE: tuple[int, int] = (224, 224)

# IMPORTANT: No normalisation is applied.
# All three models receive raw float32 pixel values in [0, 255].
# This matches the training preprocessing exactly.
IMAGE_DTYPE: str = "float32"

# --------------------------------------------------
# Locked test metrics — never fabricate or modify
# --------------------------------------------------

MODEL_METRICS: dict[str, dict[str, float]] = {
    "Custom CNN": {
        "accuracy":          0.994975,
        "macro_precision":   0.995109,
        "macro_recall":      0.995000,
        "macro_f1":          0.994999,
        "weighted_f1":       0.994974,
    },
    "MobileNetV2": {
        "accuracy":          0.996650,
        "macro_precision":   0.996711,
        "macro_recall":      0.996621,
        "macro_f1":          0.996643,
        "weighted_f1":       0.996650,
    },
    "EfficientNetB0": {
        "accuracy":          0.996650,
        "macro_precision":   0.996667,
        "macro_recall":      0.996667,
        "macro_f1":          0.996667,
        "weighted_f1":       0.996650,
    },
}

TEST_DATASET_SIZE: int = 597
