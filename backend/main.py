"""
MediLeaf AI — FastAPI Application Entry Point
===============================================
Starts the backend, loads all three models on startup,
and registers all route modules.

Run locally:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

Run in Google Colab:
    import nest_asyncio, uvicorn
    nest_asyncio.apply()
    uvicorn.run(app, host="0.0.0.0", port=8000)

Run on Render:
    Set HF_REPO_ID env var — models are downloaded from HF Hub on startup.
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.services.model_service import model_service
from backend.routes import health, prediction, explanation
from backend.config import API_HOST, API_PORT, HF_REPO_ID, MODEL_CACHE_DIR

# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# Lifespan — download models then load on startup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    1. If HF_REPO_ID is set, download model files from Hugging Face Hub
       into MODEL_CACHE_DIR (skipped if files already cached).
    2. Load all three Keras models with compile=False.
    3. Models remain in memory for the lifetime of the process.
    """
    logger.info("MediLeaf AI backend starting up...")

    # ── Step 1: Download from HF Hub if running on Render ─────────────────
    if HF_REPO_ID:
        logger.info("HF_REPO_ID is set — checking model cache...")
        try:
            from backend.startup import download_models_if_needed
            paths = download_models_if_needed()
            # Override MODEL_DIR and SHAP_DIR to point at the cache
            os.environ["MODEL_DIR"] = paths["model_dir"]
            os.environ["SHAP_DIR"]  = paths["shap_dir"]
            # Reload config values after env update
            import backend.config as cfg
            cfg.MODEL_DIR = paths["model_dir"]
            cfg.SHAP_DIR  = paths["shap_dir"]
            # Update model_service to use new paths
            from backend.services import model_service as ms_module
            ms_module.MODEL_DIR = paths["model_dir"]
            logger.info("Model cache ready at %s", paths["model_dir"])
        except Exception as exc:
            logger.error("Model download failed: %s", exc)
            logger.error(
                "Ensure HF_REPO_ID is correct and the model files "
                "exist in the Hugging Face repository."
            )
    else:
        logger.info(
            "HF_REPO_ID not set — using MODEL_DIR from environment."
        )

    # ── Step 2: Load models into memory ───────────────────────────────────
    try:
        model_service.load_all()
        logger.info("All models loaded. Backend is ready.")
    except FileNotFoundError as exc:
        logger.error("Model loading failed: %s", exc)
        logger.error(
            "On Render: set HF_REPO_ID to your Hugging Face model repo.\n"
            "Locally: set MODEL_DIR to the folder containing .keras files."
        )

    yield

    logger.info("MediLeaf AI backend shutting down.")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="MediLeaf AI",
    description=(
        "Explainable Deep Learning Mango Leaf Disease Classification API.\n\n"
        "Provides prediction and XAI explanations (Grad-CAM, SHAP) "
        "for three trained models: Custom CNN, MobileNetV2, EfficientNetB0.\n\n"
        "**Disease classes:** Anthracnose, Bacterial Canker, Cutting Weevil, "
        "Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# --------------------------------------------------
# CORS — allow Streamlit frontend on any origin
# during development; restrict in production.
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Routers
# --------------------------------------------------

app.include_router(health.router)
app.include_router(prediction.router)
app.include_router(explanation.router)
