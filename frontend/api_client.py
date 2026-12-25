"""
MediLeaf AI — API Client
==========================
All HTTP communication between the Streamlit frontend and the
FastAPI backend is centralised here.

Design rules:
  - Every method returns a plain dict on success.
  - Every method raises APIError on any failure (network, timeout,
    non-2xx response, missing field). The caller decides how to
    surface the error in the UI.
  - File bytes are sent as multipart/form-data, matching the exact
    field names expected by each FastAPI route.
  - Timeouts are separate for fast endpoints (health, models, predict)
    and slow endpoints (SHAP, Grad-CAM) to avoid premature cancellation.
  - API_BASE_URL is read from the environment so the same code works
    in local dev, Colab, and any deployed environment.
"""

import os
import base64
import logging
from io import BytesIO

import requests
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

# On Render, the fromService property in render.yaml sets API_BASE_URL to
# the backend's internal host (without scheme). Add https:// if needed.
if API_BASE_URL and not API_BASE_URL.startswith("http"):
    API_BASE_URL = "https://" + API_BASE_URL

# Timeouts in seconds
TIMEOUT_FAST: int   = int(os.getenv("API_TIMEOUT_FAST",  "30"))   # health, models, predict
TIMEOUT_GRADCAM: int = int(os.getenv("API_TIMEOUT_GRADCAM", "120"))  # Grad-CAM
TIMEOUT_SHAP: int   = int(os.getenv("API_TIMEOUT_SHAP",  "300"))  # SHAP (slow)


# --------------------------------------------------
# Custom exception
# --------------------------------------------------

class APIError(Exception):
    """
    Raised by any api_client method when the request cannot be
    completed successfully.  Carries a human-readable message
    suitable for display in the Streamlit UI.
    """
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------
# Internal helpers
# --------------------------------------------------

def _get(endpoint: str, timeout: int = TIMEOUT_FAST) -> dict:
    """
    Send a GET request and return the parsed JSON body.
    Raises APIError on any failure.
    """
    url = f"{API_BASE_URL}{endpoint}"
    try:
        response = requests.get(url, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise APIError(
            f"Cannot connect to the backend at {API_BASE_URL}. "
            "Ensure the FastAPI server is running."
        )
    except requests.exceptions.Timeout:
        raise APIError(
            f"Request to {endpoint} timed out after {timeout} s."
        )
    except requests.exceptions.RequestException as exc:
        raise APIError(f"Request failed: {exc}")

    _check_response(response, endpoint)
    return response.json()


def _post_multipart(
    endpoint: str,
    file_bytes: bytes,
    filename: str,
    extra_fields: dict | None = None,
    timeout: int = TIMEOUT_FAST,
) -> dict:
    """
    Send a POST request with multipart/form-data.

    Parameters
    ----------
    endpoint     : e.g. "/predict"
    file_bytes   : raw image bytes
    filename     : original filename, used to set the content-type hint
    extra_fields : additional form fields, e.g. {"model_name": "MobileNetV2"}
    timeout      : seconds before giving up

    Raises APIError on any failure.
    """
    url = f"{API_BASE_URL}{endpoint}"

    # Determine MIME type from filename extension
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpeg"
    mime = "image/png" if ext == "png" else "image/jpeg"

    files  = {"file": (filename, file_bytes, mime)}
    data   = extra_fields or {}

    try:
        response = requests.post(url, files=files, data=data, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise APIError(
            f"Cannot connect to the backend at {API_BASE_URL}. "
            "Ensure the FastAPI server is running."
        )
    except requests.exceptions.Timeout:
        raise APIError(
            f"Request to {endpoint} timed out after {timeout} s. "
            "The operation may still be running on the server."
        )
    except requests.exceptions.RequestException as exc:
        raise APIError(f"Request failed: {exc}")

    _check_response(response, endpoint)
    return response.json()


def _check_response(response: requests.Response, endpoint: str) -> None:
    """Raise APIError for any non-2xx response."""
    if response.status_code == 200:
        return
    # Try to extract FastAPI detail message
    try:
        body = response.json()
        detail = body.get("detail", response.text)
    except Exception:
        detail = response.text or f"HTTP {response.status_code}"

    raise APIError(
        f"Backend returned {response.status_code} for {endpoint}: {detail}",
        status_code=response.status_code,
    )


def _decode_base64_image(b64_string: str) -> Image.Image:
    """Decode a base64 PNG string into a PIL Image."""
    img_bytes = base64.b64decode(b64_string)
    return Image.open(BytesIO(img_bytes))


# --------------------------------------------------
# Public API methods
# --------------------------------------------------

def health_check() -> dict:
    """
    GET /health

    Returns
    -------
    {
        "status": "ok",
        "models_loaded": True,
        "models_available": ["Custom CNN", "MobileNetV2", "EfficientNetB0"],
        "message": "..."
    }
    Raises APIError if the backend is unreachable or unhealthy.
    """
    return _get("/health")


def list_models() -> dict:
    """
    GET /models

    Returns
    -------
    {
        "models": [{"name": ..., "filename": ..., "accuracy": ..., "macro_f1": ...}, ...],
        "class_names": [...],
        "num_classes": 8
    }
    """
    return _get("/models")


def predict(
    file_bytes: bytes,
    filename: str,
    model_name: str,
) -> dict:
    """
    POST /predict

    Returns
    -------
    {
        "result": {
            "model_name": str,
            "predicted_class": str,
            "class_index": int,
            "confidence": float,          # percentage 0–100
            "probabilities": list[float]  # 8 values
        }
    }
    """
    data = _post_multipart(
        "/predict",
        file_bytes,
        filename,
        extra_fields={"model_name": model_name},
        timeout=TIMEOUT_FAST,
    )
    if "result" not in data:
        raise APIError("Unexpected response from /predict: missing 'result' key.")
    return data["result"]


def predict_all(
    file_bytes: bytes,
    filename: str,
) -> dict:
    """
    POST /predict-all

    Returns
    -------
    {
        "results": {
            "Custom CNN":    { PredictionResult },
            "MobileNetV2":   { PredictionResult },
            "EfficientNetB0":{ PredictionResult }
        },
        "agreement": bool,
        "predicted_classes": list[str]
    }
    """
    data = _post_multipart(
        "/predict-all",
        file_bytes,
        filename,
        timeout=TIMEOUT_FAST,
    )
    if "results" not in data:
        raise APIError("Unexpected response from /predict-all: missing 'results' key.")
    return data


def explain_gradcam(
    file_bytes: bytes,
    filename: str,
    model_name: str,
) -> tuple[Image.Image, str, int]:
    """
    POST /explain/gradcam

    Returns
    -------
    (overlay_image, predicted_class, class_index)
        overlay_image  : PIL.Image  — Grad-CAM overlay, ready for st.image()
        predicted_class: str
        class_index    : int
    """
    data = _post_multipart(
        "/explain/gradcam",
        file_bytes,
        filename,
        extra_fields={"model_name": model_name},
        timeout=TIMEOUT_GRADCAM,
    )

    for key in ("heatmap_base64", "predicted_class", "class_index"):
        if key not in data:
            raise APIError(
                f"Unexpected response from /explain/gradcam: missing '{key}'."
            )

    overlay = _decode_base64_image(data["heatmap_base64"])
    return overlay, data["predicted_class"], data["class_index"]


def explain_shap(
    file_bytes: bytes,
    filename: str,
    model_name: str,
) -> tuple[Image.Image, str, int]:
    """
    POST /explain/shap

    Returns
    -------
    (shap_image, predicted_class, class_index)
        shap_image     : PIL.Image  — SHAP plot, ready for st.image()
        predicted_class: str
        class_index    : int
    """
    data = _post_multipart(
        "/explain/shap",
        file_bytes,
        filename,
        extra_fields={"model_name": model_name},
        timeout=TIMEOUT_SHAP,
    )

    for key in ("shap_image_base64", "predicted_class", "class_index"):
        if key not in data:
            raise APIError(
                f"Unexpected response from /explain/shap: missing '{key}'."
            )

    shap_img = _decode_base64_image(data["shap_image_base64"])
    return shap_img, data["predicted_class"], data["class_index"]
