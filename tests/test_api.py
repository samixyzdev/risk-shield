"""Test API schema validation, health check, and score response format."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_model():
    """Mock the model module to avoid needing actual artifacts."""
    mock_meta = {"git_hash": "abc123", "feature_version": "v1"}
    mock_thresholds = {"t_review": 0.3, "t_deny": 0.7}
    mock_importances = {"amount": 0.15, "user_txn_count_1h": 0.12}

    with patch("app.model._load") as load_mock, \
         patch("app.model._model") as model_mock, \
         patch("app.model._metadata", mock_meta), \
         patch("app.model._thresholds", mock_thresholds), \
         patch("app.model._feature_cols", ["amount", "user_txn_count_1h"]), \
         patch("app.model._feature_importances", mock_importances):

        import numpy as np

        class FakeModel:
            def predict_proba(self, X):
                n = len(X)
                return np.column_stack([np.full(n, 0.8), np.full(n, 0.2)])

        with patch("app.model._model", FakeModel()):
            from app.main import app
            yield TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, mock_model):
        resp = mock_model.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, mock_model):
        resp = mock_model.get("/health")
        data = resp.json()
        assert "status" in data
        assert "model_version" in data
        assert "feature_version" in data
        assert data["status"] == "ok"


class TestScoreEndpoint:
    def test_score_with_features(self, mock_model):
        resp = mock_model.post("/score", json={"features": {"amount": 100.0, "user_txn_count_1h": 3}})
        assert resp.status_code == 200
        data = resp.json()
        assert "fraud_probability" in data
        assert "decision" in data
        assert "reason_codes" in data
        assert data["decision"] in {"APPROVE", "REVIEW", "DENY"}
        assert 0.0 <= data["fraud_probability"] <= 1.0

    def test_score_missing_input_returns_400(self, mock_model):
        resp = mock_model.post("/score", json={})
        assert resp.status_code == 400

    def test_score_response_has_model_version(self, mock_model):
        resp = mock_model.post("/score", json={"features": {"amount": 50.0}})
        data = resp.json()
        assert "model_version" in data
        assert "threshold_version" in data


class TestBatchEndpoint:
    def test_batch_score(self, mock_model):
        txns = [{"amount": 100.0}, {"amount": 200.0}]
        resp = mock_model.post("/score_batch", json={"transactions": txns})
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data
        assert len(data["results"]) == 2

    def test_batch_limit(self, mock_model):
        # Test exceeding batch limit (default 1000)
        txns = [{"amount": i} for i in range(1001)]
        resp = mock_model.post("/score_batch", json={"transactions": txns})
        assert resp.status_code == 400


class TestMetricsEndpoint:
    def test_metrics_schema(self, mock_model):
        resp = mock_model.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_requests" in data
        assert "decisions" in data
