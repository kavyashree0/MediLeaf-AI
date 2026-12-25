"""
MediLeaf AI — Health Endpoint Tests
======================================
Tests for GET / and GET /health.
These tests use mock models and do not require real .keras files.

Run:
    pytest tests/test_health.py -v
"""

import pytest


class TestRoot:
    """GET / — API root"""

    def test_returns_200(self, client_with_mocks):
        response = client_with_mocks.get("/")
        assert response.status_code == 200

    def test_response_has_name(self, client_with_mocks):
        body = client_with_mocks.get("/").json()
        assert "name" in body
        assert "MediLeaf" in body["name"]

    def test_response_has_version(self, client_with_mocks):
        body = client_with_mocks.get("/").json()
        assert "version" in body
        assert body["version"] == "1.0.0"

    def test_response_has_docs_url(self, client_with_mocks):
        body = client_with_mocks.get("/").json()
        assert "docs_url" in body
        assert body["docs_url"] == "/docs"

    def test_response_has_description(self, client_with_mocks):
        body = client_with_mocks.get("/").json()
        assert "description" in body
        assert len(body["description"]) > 0


class TestHealth:
    """GET /health — model loading status"""

    def test_returns_200(self, client_with_mocks):
        response = client_with_mocks.get("/health")
        assert response.status_code == 200

    def test_status_is_ok(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        assert body["status"] == "ok"

    def test_models_loaded_true_when_mocked(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        assert body["models_loaded"] is True

    def test_models_available_contains_three_models(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        assert "models_available" in body
        assert len(body["models_available"]) == 3

    def test_models_available_contains_expected_names(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        expected = {"Custom CNN", "MobileNetV2", "EfficientNetB0"}
        assert set(body["models_available"]) == expected

    def test_message_field_present(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        assert "message" in body
        assert len(body["message"]) > 0

    def test_response_schema_complete(self, client_with_mocks):
        body = client_with_mocks.get("/health").json()
        required_keys = {"status", "models_loaded", "models_available", "message"}
        assert required_keys.issubset(body.keys())
