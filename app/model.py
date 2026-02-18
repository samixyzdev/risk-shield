"""Model loading and prediction."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS = _ROOT / "artifacts"

_model = None
_thresholds = None
_feature_cols = None
_feature_importances = None
_metadata = None


def _load():
    global _model, _thresholds, _feature_cols, _feature_importances, _metadata
    if _model is not None:
        return

    _model = joblib.load(_ARTIFACTS / "model.pkl")
    _feature_cols = joblib.load(_ARTIFACTS / "feature_cols.pkl")

    with open(_ARTIFACTS / "thresholds.json") as f:
        _thresholds = json.load(f)

    with open(_ARTIFACTS / "feature_importances.json") as f:
        _feature_importances = json.load(f)

    meta_path = _ARTIFACTS / "run_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            _metadata = json.load(f)
    else:
        _metadata = {}


def get_feature_cols() -> list[str]:
    _load()
    return _feature_cols


def get_thresholds() -> dict:
    _load()
    return _thresholds


def get_metadata() -> dict:
    _load()
    return _metadata


def predict(features: dict[str, float]) -> dict[str, Any]:
    """Score a single transaction given its features."""
    _load()
    x = np.array([[features.get(c, 0.0) for c in _feature_cols]])
    x = np.nan_to_num(x, 0)
    prob = float(_model.predict_proba(x)[0, 1])

    t_review = _thresholds["t_review"]
    t_deny = _thresholds["t_deny"]

    if prob >= t_deny:
        decision = "DENY"
    elif prob >= t_review:
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    return {
        "fraud_probability": round(prob, 6),
        "decision": decision,
        "model_version": _metadata.get("git_hash", "unknown"),
        "threshold_version": f"review={t_review},deny={t_deny}",
    }


def predict_batch(feature_list: list[dict[str, float]]) -> list[dict[str, Any]]:
    """Score a batch of transactions."""
    _load()
    x = np.array([[f.get(c, 0.0) for c in _feature_cols] for f in feature_list])
    x = np.nan_to_num(x, 0)
    probs = _model.predict_proba(x)[:, 1]

    t_review = _thresholds["t_review"]
    t_deny = _thresholds["t_deny"]

    results = []
    for prob in probs:
        prob = float(prob)
        if prob >= t_deny:
            decision = "DENY"
        elif prob >= t_review:
            decision = "REVIEW"
        else:
            decision = "APPROVE"
        results.append({
            "fraud_probability": round(prob, 6),
            "decision": decision,
        })
    return results


def get_feature_importances() -> dict[str, float]:
    _load()
    return _feature_importances
