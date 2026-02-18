"""Golden file test for scoring determinism."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@pytest.fixture
def mock_model_for_determinism():
    """Create a deterministic mock model."""
    import numpy as np

    class DeterministicModel:
        def predict_proba(self, X):
            # Deterministic scoring based on sum of features
            scores = 1.0 / (1.0 + np.exp(-np.sum(X, axis=1) / 10))
            return np.column_stack([1 - scores, scores])

    mock_meta = {"git_hash": "test", "feature_version": "v1"}
    mock_thresholds = {"t_review": 0.3, "t_deny": 0.7}
    mock_cols = ["amount", "user_txn_count_1h", "hour_of_day"]
    mock_importances = {"amount": 0.5, "user_txn_count_1h": 0.3, "hour_of_day": 0.2}

    with patch("app.model._model", DeterministicModel()), \
         patch("app.model._metadata", mock_meta), \
         patch("app.model._thresholds", mock_thresholds), \
         patch("app.model._feature_cols", mock_cols), \
         patch("app.model._feature_importances", mock_importances):
        from app.model import predict
        yield predict


class TestScoringDeterminism:
    def test_same_input_same_output(self, mock_model_for_determinism):
        predict = mock_model_for_determinism
        features = {"amount": 100.0, "user_txn_count_1h": 5, "hour_of_day": 14}

        result1 = predict(features)
        result2 = predict(features)

        assert result1["fraud_probability"] == result2["fraud_probability"]
        assert result1["decision"] == result2["decision"]

    def test_deterministic_across_calls(self, mock_model_for_determinism):
        predict = mock_model_for_determinism
        test_cases = [
            {"amount": 10.0, "user_txn_count_1h": 0, "hour_of_day": 10},
            {"amount": 500.0, "user_txn_count_1h": 10, "hour_of_day": 3},
            {"amount": 50.0, "user_txn_count_1h": 2, "hour_of_day": 15},
        ]

        results_run1 = [predict(f) for f in test_cases]
        results_run2 = [predict(f) for f in test_cases]

        for r1, r2 in zip(results_run1, results_run2):
            assert r1["fraud_probability"] == r2["fraud_probability"]
            assert r1["decision"] == r2["decision"]

    def test_probability_bounds(self, mock_model_for_determinism):
        predict = mock_model_for_determinism
        result = predict({"amount": 100.0, "user_txn_count_1h": 5, "hour_of_day": 14})
        assert 0.0 <= result["fraud_probability"] <= 1.0
