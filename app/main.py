"""FastAPI scoring service for RiskShield."""

import time
from collections import defaultdict
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.explainer import explain
from app.features import compute_features_for_txn
from app.model import get_metadata, get_thresholds, predict, predict_batch
from pipelines.config_loader import load_config

app = FastAPI(title="RiskShield", version="1.0.0", description="Fraud/Risk ML Scoring API")

# Simple in-memory counters
_counters: dict[str, Any] = defaultdict(int)
_latencies: list[float] = []

cfg = load_config()
BATCH_LIMIT = cfg["api"]["batch_limit"]
TOP_K = cfg["api"]["top_k_reasons"]


# --- Request/Response models ---
class ScoreRequest(BaseModel):
    features: dict[str, float] | None = None
    # Raw input mode
    user_id: str | None = None
    amount: float | None = None
    device_id: str | None = None
    email: str | None = None
    billing_zip: str | None = None
    shipping_zip: str | None = None
    event_time: str | None = None
    card_bin: str | None = None


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: str
    reason_codes: list[dict] = Field(default_factory=list)
    model_version: str = ""
    threshold_version: str = ""


class BatchScoreRequest(BaseModel):
    transactions: list[dict[str, float]]


class BatchScoreResponse(BaseModel):
    results: list[dict]


class HealthResponse(BaseModel):
    status: str
    model_version: str
    feature_version: str


class MetricsResponse(BaseModel):
    total_requests: int
    score_requests: int
    batch_requests: int
    avg_latency_ms: float
    decisions: dict[str, int]


# --- Endpoints ---
@app.get("/health", response_model=HealthResponse)
def health():
    meta = get_metadata()
    return HealthResponse(
        status="ok",
        model_version=meta.get("git_hash", "unknown"),
        feature_version=meta.get("feature_version", "v1"),
    )


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    start = time.time()
    _counters["total_requests"] += 1
    _counters["score_requests"] += 1

    if req.features:
        features = req.features
    elif req.user_id and req.amount is not None:
        features = compute_features_for_txn(
            user_id=req.user_id,
            amount=req.amount,
            device_id=req.device_id or "",
            email=req.email or "",
            billing_zip=req.billing_zip or "",
            shipping_zip=req.shipping_zip or "",
            event_time=req.event_time or "",
            card_bin=req.card_bin or "",
        )
    else:
        raise HTTPException(400, "Provide either 'features' dict or raw transaction fields")

    result = predict(features)
    reasons = explain(features, top_k=TOP_K)

    _counters[f"decision_{result['decision']}"] += 1
    elapsed = (time.time() - start) * 1000
    _latencies.append(elapsed)

    return ScoreResponse(
        fraud_probability=result["fraud_probability"],
        decision=result["decision"],
        reason_codes=reasons,
        model_version=result["model_version"],
        threshold_version=result["threshold_version"],
    )


@app.post("/score_batch", response_model=BatchScoreResponse)
def score_batch(req: BatchScoreRequest):
    start = time.time()
    _counters["total_requests"] += 1
    _counters["batch_requests"] += 1

    if len(req.transactions) > BATCH_LIMIT:
        raise HTTPException(400, f"Batch size exceeds limit of {BATCH_LIMIT}")

    results = predict_batch(req.transactions)
    for r in results:
        _counters[f"decision_{r['decision']}"] += 1

    elapsed = (time.time() - start) * 1000
    _latencies.append(elapsed)

    return BatchScoreResponse(results=results)


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    avg_lat = sum(_latencies) / len(_latencies) if _latencies else 0.0
    return MetricsResponse(
        total_requests=_counters["total_requests"],
        score_requests=_counters["score_requests"],
        batch_requests=_counters["batch_requests"],
        avg_latency_ms=round(avg_lat, 2),
        decisions={
            "APPROVE": _counters["decision_APPROVE"],
            "REVIEW": _counters["decision_REVIEW"],
            "DENY": _counters["decision_DENY"],
        },
    )
