"""
MediLeaf AI — Test Configuration and Shared Fixtures
======================================================
Provides pytest fixtures used across all test modules.

IMPORTANT — these tests require the FastAPI backend to be importable
and the three trained .keras model files to be present at MODEL_DIR.
Tests that require loaded models are marked with @pytest.mark.requires_models
and will be skipped automatically if model files are absent.

Run all tests:
    pytest tests/ -v

Run only tests that do not need models:
    pytest tests/ -v -m "not requires_models"
"""

import io
import os
import pytest
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_jpeg_bytes(width: int = 224, height: int = 224) -> bytes:
    """Return raw JPEG bytes of a synthetic RGB image."""
    arr = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def make_png_bytes(width: int = 224, height: int = 224) -> bytes:
    """Return raw PNG bytes of a synthetic RGB image."""
    arr = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def jpeg_bytes() -> bytes:
    """224×224 synthetic JPEG image bytes."""
    return make_jpeg_bytes()


@pytest.fixture(scope="session")
def png_bytes() -> bytes:
    """224×224 synthetic PNG image bytes."""
    return make_png_bytes()


@pytest.fixture(scope="session")
def small_jpeg_bytes() -> bytes:
    """50×50 synthetic JPEG — tests that the backend handles non-standard sizes."""
    return make_jpeg_bytes(50, 50)


@pytest.fixture(scope="session")
def mock_model():
    """
    A mock Keras model that returns uniform probabilities for 8 classes.
    Used for tests that do not require real model weights.
    """
    model = MagicMock()
    # Uniform softmax output — class 0 will always win (argmax = 0)
    uniform = np.array([[0.125] * 8], dtype="float32")
    model.predict.return_value = uniform
    model.input_shape  = (None, 224, 224, 3)
    model.output_shape = (None, 8)
    return model


@pytest.fixture(scope="session")
def mock_model_service(mock_model):
    """
    A mock ModelService with all three models set to the uniform mock model.
    Injected into the FastAPI app via dependency override or direct patch.
    """
    from backend.config import MODEL_FILES
    service = MagicMock()
    service.is_loaded.return_value = True
    service.get_model.return_value = mock_model
    service.get_all.return_value   = {name: mock_model for name in MODEL_FILES}
    service.available_names.return_value = list(MODEL_FILES.keys())
    return service


@pytest.fixture(scope="session")
def client_with_mocks(mock_model_service):
    """
    FastAPI TestClient with the model_service singleton patched to use
    mock models. No real .keras files are needed for these tests.
    """
    with patch("backend.services.model_service.model_service", mock_model_service):
        with patch("backend.routes.prediction.model_service", mock_model_service):
            with patch("backend.routes.explanation.model_service", mock_model_service):
                with patch("backend.routes.health.model_service", mock_model_service):
                    from backend.main import app
                    with TestClient(app, raise_server_exceptions=False) as c:
                        yield c


@pytest.fixture(scope="session")
def models_available() -> bool:
    """
    Returns True if all three .keras model files exist on disk.
    Used to conditionally skip integration tests.
    """
    from backend.config import MODEL_DIR, MODEL_FILES
    return all(
        os.path.exists(os.path.join(MODEL_DIR, fname))
        for fname in MODEL_FILES.values()
    )


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_models: mark test as requiring real .keras model files on disk"
    )
