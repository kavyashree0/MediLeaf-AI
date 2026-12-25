"""
MediLeaf AI — Prediction Endpoint Tests
=========================================
Tests for:
  - POST /predict       — single model prediction
  - POST /predict-all   — all three models
  - POST /explain/gradcam
  - POST /explain/shap
  - Input validation    — wrong type, empty file, unknown model name
  - Backend unavailable error handling

All tests in this module use mock models (no .keras files required)
except the class TestRealPredictionIntegration which is marked
@pytest.mark.requires_models.

Run:
    pytest tests/test_prediction.py -v
"""

import io
import base64
import pytest
import numpy as np
from PIL import Image
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _jpeg_file(size=(224, 224)):
    arr = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def _png_file(size=(224, 224)):
    arr = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _post_predict(client, file_bytes, model_name, mime="image/jpeg"):
    return client.post(
        "/predict",
        files={"file": ("leaf.jpg", file_bytes, mime)},
        data={"model_name": model_name},
    )


def _post_predict_all(client, file_bytes, mime="image/jpeg"):
    return client.post(
        "/predict-all",
        files={"file": ("leaf.jpg", file_bytes, mime)},
    )


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------

class TestPredictEndpoint:

    def test_returns_200_for_valid_jpeg(self, client_with_mocks, jpeg_bytes):
        r = _post_predict(client_with_mocks, jpeg_bytes, "MobileNetV2")
        assert r.status_code == 200

    def test_returns_200_for_valid_png(self, client_with_mocks, png_bytes):
        r = _post_predict(client_with_mocks, png_bytes, "MobileNetV2", mime="image/png")
        assert r.status_code == 200

    def test_response_has_result_key(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "MobileNetV2").json()
        assert "result" in body

    def test_result_has_predicted_class(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "Custom CNN").json()
        assert "predicted_class" in body["result"]

    def test_result_predicted_class_is_valid(self, client_with_mocks, jpeg_bytes):
        from backend.config import CLASS_NAMES
        body = _post_predict(client_with_mocks, jpeg_bytes, "EfficientNetB0").json()
        assert body["result"]["predicted_class"] in CLASS_NAMES

    def test_result_confidence_is_percentage(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "MobileNetV2").json()
        confidence = body["result"]["confidence"]
        assert 0.0 <= confidence <= 100.0

    def test_result_confidence_greater_than_one(self, client_with_mocks, jpeg_bytes):
        """Mock model returns uniform 0.125 per class → 12.5% confidence."""
        body = _post_predict(client_with_mocks, jpeg_bytes, "MobileNetV2").json()
        assert body["result"]["confidence"] > 1.0

    def test_result_probabilities_length_8(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "Custom CNN").json()
        assert len(body["result"]["probabilities"]) == 8

    def test_result_class_index_valid_range(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "MobileNetV2").json()
        assert 0 <= body["result"]["class_index"] <= 7

    def test_result_model_name_matches_request(self, client_with_mocks, jpeg_bytes):
        body = _post_predict(client_with_mocks, jpeg_bytes, "EfficientNetB0").json()
        assert body["result"]["model_name"] == "EfficientNetB0"

    def test_all_three_model_names_accepted(self, client_with_mocks, jpeg_bytes):
        for model in ["Custom CNN", "MobileNetV2", "EfficientNetB0"]:
            r = _post_predict(client_with_mocks, jpeg_bytes, model)
            assert r.status_code == 200, f"{model} returned {r.status_code}"

    # ── Error cases ────────────────────────────────────────────────────────

    def test_unknown_model_name_returns_400(self, client_with_mocks, jpeg_bytes):
        r = _post_predict(client_with_mocks, jpeg_bytes, "InvalidModel")
        assert r.status_code == 400

    def test_unsupported_mime_type_returns_400(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict",
            files={"file": ("doc.pdf", b"not an image", "application/pdf")},
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 400

    def test_plain_text_returns_400(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict",
            files={"file": ("test.txt", b"hello world", "text/plain")},
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 400

    def test_empty_file_returns_400(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 400

    def test_missing_model_name_returns_422(self, client_with_mocks, jpeg_bytes):
        r = client_with_mocks.post(
            "/predict",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
            # model_name omitted
        )
        assert r.status_code == 422

    def test_missing_file_returns_422(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict",
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 422

    def test_error_response_has_detail(self, client_with_mocks, jpeg_bytes):
        r = _post_predict(client_with_mocks, jpeg_bytes, "InvalidModel")
        body = r.json()
        assert "detail" in body


# ---------------------------------------------------------------------------
# POST /predict-all
# ---------------------------------------------------------------------------

class TestPredictAllEndpoint:

    def test_returns_200(self, client_with_mocks, jpeg_bytes):
        r = _post_predict_all(client_with_mocks, jpeg_bytes)
        assert r.status_code == 200

    def test_results_contains_three_models(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        assert len(body["results"]) == 3

    def test_results_keys_are_model_names(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        assert set(body["results"].keys()) == {
            "Custom CNN", "MobileNetV2", "EfficientNetB0"
        }

    def test_agreement_field_present(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        assert "agreement" in body
        assert isinstance(body["agreement"], bool)

    def test_agreement_true_when_all_predict_same(self, client_with_mocks, jpeg_bytes):
        """Mock model always returns class 0 → all three agree."""
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        assert body["agreement"] is True

    def test_predicted_classes_list_length_3(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        assert len(body["predicted_classes"]) == 3

    def test_each_result_has_confidence(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        for name, result in body["results"].items():
            assert "confidence" in result, f"{name} missing confidence"
            assert 0.0 <= result["confidence"] <= 100.0

    def test_each_result_has_probabilities(self, client_with_mocks, jpeg_bytes):
        body = _post_predict_all(client_with_mocks, jpeg_bytes).json()
        for name, result in body["results"].items():
            assert len(result["probabilities"]) == 8

    def test_unsupported_mime_returns_400(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict-all",
            files={"file": ("test.txt", b"not image", "text/plain")},
        )
        assert r.status_code == 400

    def test_empty_file_returns_400(self, client_with_mocks):
        r = client_with_mocks.post(
            "/predict-all",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# Backend unavailable — models_loaded = False
# ---------------------------------------------------------------------------

class TestBackendUnavailable:
    """
    Simulate the backend starting up without models loaded.
    Service layer is healthy but model_service.is_loaded() returns False.
    """

    @pytest.fixture
    def client_no_models(self):
        unloaded = MagicMock()
        unloaded.is_loaded.return_value = False
        with patch("backend.routes.prediction.model_service", unloaded):
            with patch("backend.routes.explanation.model_service", unloaded):
                with patch("backend.routes.health.model_service", unloaded):
                    from backend.main import app
                    from fastapi.testclient import TestClient
                    with TestClient(app, raise_server_exceptions=False) as c:
                        yield c

    def test_health_still_returns_200(self, client_no_models):
        r = client_no_models.get("/health")
        assert r.status_code == 200

    def test_health_models_loaded_is_false(self, client_no_models):
        body = client_no_models.get("/health").json()
        assert body["models_loaded"] is False

    def test_predict_returns_503(self, client_no_models, jpeg_bytes):
        r = client_no_models.post(
            "/predict",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 503

    def test_predict_all_returns_503(self, client_no_models, jpeg_bytes):
        r = client_no_models.post(
            "/predict-all",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert r.status_code == 503


# ---------------------------------------------------------------------------
# Real model integration tests (skipped when .keras files absent)
# ---------------------------------------------------------------------------

@pytest.mark.requires_models
class TestRealPredictionIntegration:

    @pytest.fixture(scope="class")
    def real_client(self):
        """TestClient using the real model_service singleton (loads from disk)."""
        from backend.services.model_service import model_service
        model_service.load_all()
        from backend.main import app
        from fastapi.testclient import TestClient
        with TestClient(app) as c:
            yield c

    def test_real_predict_returns_200(self, real_client, jpeg_bytes, models_available):
        if not models_available:
            pytest.skip("Model files not present.")
        r = real_client.post(
            "/predict",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
            data={"model_name": "MobileNetV2"},
        )
        assert r.status_code == 200

    def test_real_predict_all_returns_200(self, real_client, jpeg_bytes, models_available):
        if not models_available:
            pytest.skip("Model files not present.")
        r = real_client.post(
            "/predict-all",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert r.status_code == 200

    def test_real_gradcam_returns_base64_png(self, real_client, jpeg_bytes, models_available):
        if not models_available:
            pytest.skip("Model files not present.")
        r = real_client.post(
            "/explain/gradcam",
            files={"file": ("leaf.jpg", jpeg_bytes, "image/jpeg")},
            data={"model_name": "EfficientNetB0"},
        )
        assert r.status_code == 200
        body = r.json()
        assert "heatmap_base64" in body
        # Verify it decodes to a valid PNG
        img_bytes = base64.b64decode(body["heatmap_base64"])
        img = Image.open(io.BytesIO(img_bytes))
        assert img.format == "PNG"
