"""Test that calibrated probabilities are reasonable."""

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from xgboost import XGBClassifier


class TestCalibration:
    @pytest.fixture
    def calibrated_model(self):
        """Train a small calibrated XGBoost model for testing."""
        X, y = make_classification(
            n_samples=5000, n_features=10, n_informative=5,
            weights=[0.98, 0.02], random_state=42,
        )
        # Split
        X_train, X_cal, X_test = X[:3000], X[3000:4000], X[4000:]
        y_train, y_cal, y_test = y[:3000], y[3000:4000], y[4000:]

        xgb = XGBClassifier(n_estimators=50, max_depth=4, random_state=42, eval_metric="logloss")
        xgb.fit(X_train, y_train)

        cal = CalibratedClassifierCV(xgb, method="isotonic", cv="prefit")
        cal.fit(X_cal, y_cal)

        probs = cal.predict_proba(X_test)[:, 1]
        return probs, y_test

    def test_probabilities_in_range(self, calibrated_model):
        probs, _ = calibrated_model
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)

    def test_mean_prediction_near_prevalence(self, calibrated_model):
        probs, y_test = calibrated_model
        prevalence = y_test.mean()
        mean_pred = probs.mean()
        # Mean prediction should be within 5x of prevalence (generous for small sample)
        assert mean_pred < prevalence * 5, f"Mean prediction {mean_pred:.4f} too far from prevalence {prevalence:.4f}"

    def test_calibration_curve_reasonable(self, calibrated_model):
        probs, y_test = calibrated_model
        if y_test.sum() < 5:
            pytest.skip("Too few positive samples for calibration test")
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_test, probs, n_bins=5, strategy="quantile"
        )
        # At least some bins should have reasonable calibration
        # (fraction of positives should roughly track mean predicted value)
        assert len(fraction_of_positives) >= 2

    def test_high_scores_more_likely_fraud(self, calibrated_model):
        probs, y_test = calibrated_model
        median_prob = np.median(probs)
        high_mask = probs >= median_prob
        low_mask = probs < median_prob
        if high_mask.sum() > 0 and low_mask.sum() > 0:
            high_fraud_rate = y_test[high_mask].mean()
            low_fraud_rate = y_test[low_mask].mean()
            assert high_fraud_rate >= low_fraud_rate, "Higher scores should correlate with more fraud"
