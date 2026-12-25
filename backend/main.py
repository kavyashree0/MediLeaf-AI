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
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.services.model_service import model_service
from backend.routes import health, prediction, explanation
from backend.config import API_HOST, API_PORT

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
# Lifespan — model loading on startup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all three Keras models once when the server starts.
    Models remain in memory for the lifetime of the process.
    Raises FileNotFoundError on startup if any model file is missing.
    """
    logger.info("MediLeaf AI backend starting up...")
    logger.info("Loading models from MODEL_DIR...")

    try:
        model_service.load_all()
        logger.info("All models loaded. Backend is ready.")
    except FileNotFoundError as exc:
        logger.error("Model loading failed: %s", exc)
        logger.error(
            "Set the MODEL_DIR environment variable to the correct path "
            "and restart the server."
        )
        # Allow startup to continue so /health can report the failure
        # rather than crashing before any requests can be served.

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
