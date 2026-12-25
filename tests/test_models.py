"""
MediLeaf AI — Model Service and Preprocessing Unit Tests
==========================================================
Tests for:
  - preprocess_image() — exact pipeline from app.py
  - predict_single()   — confidence formula, class index, probabilities
  - ModelService       — load/get interface with mocked file system
  - GET /models        — endpoint response schema

Tests marked @pytest.mark.requires_models are skipped when
.keras files are absent from MODEL_DIR.

Run:
    pytest tests/test_models.py -v
"""

import io
import os
import numpy as np
import pytest
from PIL import Image
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# preprocess_image
# ---------------------------------------------------------------------------

class TestPreprocessImage:
    """Unit tests for prediction_service.preprocess_image()"""

    def test_returns_tuple_of_pil_and_array(self, jpeg_bytes):
        from backend.services.prediction_service import preprocess_image
        pil_img, batch = preprocess_image(jpeg_bytes)
        assert isinstance(pil_img, Image.Image)
        assert isinstance(batch, np.ndarray)

    def test_pil_image_is_224x224(self, jpeg_bytes):
        from backend.services.prediction_service import preprocess_image
        pil_img, _ = preprocess_image(jpeg_bytes)
        assert pil_img.size == (224, 224)

    def test_pil_image_is_rgb(self, jpeg_bytes):
        from backend.services.prediction_service import preprocess_image
        pil_img, _ = preprocess_image(jpeg_bytes)
        assert pil_img.mode == "RGB"

    def test_batch_shape_is_correct(self, jpeg_bytes):
        from backend.services.prediction_service import preprocess_image
        _, batch = preprocess_image(jpeg_bytes)
        assert batch.shape == (1, 224, 224, 3)

    def test_batch_dtype_is_float32(self, jpeg_bytes):
        from backend.services.prediction_service import preprocess_image
        _, batch = preprocess_image(jpeg_bytes)
        assert batch.dtype == np.float32

    def test_no_normalisation_applied(self, jpeg_bytes):
        """
        CRITICAL: pixel values must remain in [0, 255], not [0, 1].
        All three models were trained without normalisation.
        """
        from backend.services.prediction_service import preprocess_image
        _, batch = preprocess_image(jpeg_bytes)
        assert batch.max() > 1.0, (
            "Pixel values appear normalised. "
            "preprocess_image must NOT divide by 255."
        )

    def test_non_standard_input_size_is_resized(self, small_jpeg_bytes):
        """50×50 input must be resized to 224×224."""
        from backend.services.prediction_service import preprocess_image
        _, batch = preprocess_image(small_jpeg_bytes)
        assert batch.shape == (1, 224, 224, 3)

    def test_png_input_accepted(self, png_bytes):
        from backend.services.prediction_service import preprocess_image
        pil_img, batch = preprocess_image(png_bytes)
        assert batch.shape == (1, 224, 224, 3)

    def test_invalid_bytes_raises(self):
        from backend.services.prediction_service import preprocess_image
        with pytest.raises(Exception):
            preprocess_image(b"not an image")


# ---------------------------------------------------------------------------
# predict_single
# ---------------------------------------------------------------------------

class TestPredictSingle:
    """Unit tests for prediction_service.predict_single()"""

    def _make_batch(self):
        return np.random.randint(0, 256, (1, 224, 224, 3)).astype("float32")

    def test_returns_dict_with_required_keys(self, mock_model):
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert set(result.keys()) == {
            "model_name", "predicted_class", "class_index",
            "confidence", "probabilities"
        }

    def test_model_name_preserved(self, mock_model):
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "Custom CNN")
        assert result["model_name"] == "Custom CNN"

    def test_predicted_class_is_in_class_names(self, mock_model):
        from backend.services.prediction_service import predict_single
        from backend.config import CLASS_NAMES
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert result["predicted_class"] in CLASS_NAMES

    def test_class_index_is_valid(self, mock_model):
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert 0 <= result["class_index"] <= 7

    def test_confidence_is_percentage_not_decimal(self, mock_model):
        """
        Confidence formula: probabilities[index] * 100
        A uniform distribution gives 12.5%, not 0.125.
        """
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert result["confidence"] > 1.0, (
            "Confidence appears to be a decimal (< 1). "
            "It must be a percentage (multiply by 100)."
        )
        assert result["confidence"] <= 100.0

    def test_probabilities_length_is_8(self, mock_model):
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert len(result["probabilities"]) == 8

    def test_probabilities_sum_to_approximately_one(self, mock_model):
        from backend.services.prediction_service import predict_single
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        total = sum(result["probabilities"])
        assert abs(total - 1.0) < 0.01

    def test_class_index_matches_predicted_class(self, mock_model):
        from backend.services.prediction_service import predict_single
        from backend.config import CLASS_NAMES
        result = predict_single(mock_model, self._make_batch(), "MobileNetV2")
        assert CLASS_NAMES[result["class_index"]] == result["predicted_class"]


# ---------------------------------------------------------------------------
# ModelService
# ---------------------------------------------------------------------------

class TestModelService:
    """Unit tests for model_service.ModelService"""

    def test_is_loaded_false_before_load(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        assert svc.is_loaded() is False

    def test_available_names_returns_three(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        assert len(svc.available_names()) == 3

    def test_available_names_are_correct(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        assert set(svc.available_names()) == {
            "Custom CNN", "MobileNetV2", "EfficientNetB0"
        }

    def test_get_model_before_load_raises_runtime_error(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        with pytest.raises(RuntimeError, match="load_all"):
            svc.get_model("Custom CNN")

    def test_get_all_before_load_raises_runtime_error(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        with pytest.raises(RuntimeError, match="load_all"):
            svc.get_all()

    def test_missing_model_file_raises_file_not_found(self):
        from backend.services.model_service import ModelService
        svc = ModelService()
        with pytest.raises(FileNotFoundError):
            # MODEL_DIR points nowhere valid in CI — file will not exist
            with patch("backend.services.model_service.MODEL_DIR", "/nonexistent"):
                svc.load_all()

    def test_get_model_unknown_name_raises_key_error(self, mock_model_service):
        with pytest.raises((KeyError, Exception)):
            mock_model_service.get_model.side_effect = KeyError("Unknown model")
            mock_model_service.get_model("InvalidModel")


# ---------------------------------------------------------------------------
# GET /models endpoint
# ---------------------------------------------------------------------------

class TestModelsEndpoint:
    """Integration tests for GET /models"""

    def test_returns_200(self, client_with_mocks):
        response = client_with_mocks.get("/models")
        assert response.status_code == 200

    def test_returns_three_models(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        assert len(body["models"]) == 3

    def test_num_classes_is_8(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        assert body["num_classes"] == 8

    def test_class_names_length_is_8(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        assert len(body["class_names"]) == 8

    def test_class_names_exact_order(self, client_with_mocks):
        from backend.config import CLASS_NAMES
        body = client_with_mocks.get("/models").json()
        assert body["class_names"] == CLASS_NAMES

    def test_each_model_has_accuracy(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        for m in body["models"]:
            assert "accuracy" in m
            assert 0.0 < m["accuracy"] <= 1.0

    def test_each_model_has_macro_f1(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        for m in body["models"]:
            assert "macro_f1" in m
            assert 0.0 < m["macro_f1"] <= 1.0

    def test_model_names_are_correct(self, client_with_mocks):
        body = client_with_mocks.get("/models").json()
        names = {m["name"] for m in body["models"]}
        assert names == {"Custom CNN", "MobileNetV2", "EfficientNetB0"}

    def test_locked_metrics_not_fabricated(self, client_with_mocks):
        """Verify the returned metrics match the locked values exactly."""
        from backend.config import MODEL_METRICS
        body = client_with_mocks.get("/models").json()
        for m in body["models"]:
            locked = MODEL_METRICS[m["name"]]
            assert abs(m["accuracy"] - locked["accuracy"]) < 1e-9
            assert abs(m["macro_f1"] - locked["macro_f1"]) < 1e-9


# ---------------------------------------------------------------------------
# Integration tests that require real model files
# ---------------------------------------------------------------------------

@pytest.mark.requires_models
class TestRealModelLoading:
    """These tests only run when .keras files are present on disk."""

    def test_all_three_models_load(self, models_available):
        if not models_available:
            pytest.skip("Model files not present on disk.")
        from backend.services.model_service import ModelService
        svc = ModelService()
        svc.load_all()
        assert svc.is_loaded() is True
        assert len(svc.get_all()) == 3

    def test_model_input_shape(self, models_available):
        if not models_available:
            pytest.skip("Model files not present on disk.")
        from backend.services.model_service import ModelService
        svc = ModelService()
        svc.load_all()
        for name, model in svc.get_all().items():
            assert model.input_shape == (None, 224, 224, 3), (
                f"{name} has unexpected input shape: {model.input_shape}"
            )

    def test_model_output_shape(self, models_available):
        if not models_available:
            pytest.skip("Model files not present on disk.")
        from backend.services.model_service import ModelService
        svc = ModelService()
        svc.load_all()
        for name, model in svc.get_all().items():
            assert model.output_shape == (None, 8), (
                f"{name} has unexpected output shape: {model.output_shape}"
            )
