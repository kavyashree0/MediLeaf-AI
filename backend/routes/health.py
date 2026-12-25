"""
MediLeaf AI — Health Routes
=============================
GET /         — API root, name + version
GET /health   — model loading status
"""

import logging
from fastapi import APIRouter

from backend.schemas.response import HealthResponse, RootResponse
from backend.services.model_service import model_service
from backend.config import MODEL_FILES

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/",
    response_model=RootResponse,
    summary="API root",
)
async def root() -> RootResponse:
    """Return API name, version and docs link."""
    return RootResponse(
        name="MediLeaf AI",
        version="1.0.0",
        description=(
            "Explainable Deep Learning Mango Leaf Disease "
            "Classification API"
        ),
        docs_url="/docs",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application health and model status",
)
async def health() -> HealthResponse:
    """
    Return backend health status and report which models are loaded.
    A 200 response with models_loaded=False means the backend started
    but model files could not be found on startup.
    """
    loaded = model_service.is_loaded()

    return HealthResponse(
        status="ok",
        models_loaded=loaded,
        models_available=list(MODEL_FILES.keys()),
        message=(
            "MediLeaf AI backend is running. All models loaded."
            if loaded
            else "MediLeaf AI backend is running. Models not yet loaded."
        ),
    )
