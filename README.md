# RiskShield

Production-style fraud/risk ML scoring platform demonstrating leakage-safe feature engineering, XGBoost with calibration, REST API serving, batch scoring, and drift monitoring.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RiskShield                               │
├──────────────┬──────────────┬───────────────┬──────────────────-─┤
│  Seed Data   │  Feature Eng │   Training    │    Monitoring      │
│  (synthetic  │  (SQL-first, │  (XGBoost +   │  (PSI, KS test,    │
│   generator) │   leakage-   │   calibration │   drift alerts)    │
│              │   safe)      │   + threshold │                    │
│              │              │   optim.)     │                    │
├──────────────┴──────────────┴───────────────┴────────────────────┤
│                         DuckDB / Postgres                        │
├──────────────────────────────────────────────────────────────────┤
│                     FastAPI Scoring Service                       │
│  POST /score  │  POST /score_batch  │  GET /health  │  GET /metrics│
└──────────────────────────────────────────────────────────────────┘
```

## Quickstart

### Local Development (DuckDB)

```bash
cd riskshield

# Install dependencies
pip install -r requirements.txt

# 1. Generate synthetic data (~100K transactions, ~2% fraud)
make seed_data

# 2. Compute leakage-safe features
make features

# 3. Train model (Logistic Regression baseline + XGBoost + calibration)
make train

# 4. Start API server
make serve
# → http://localhost:8000/docs for OpenAPI

# 5. Score a transaction
curl -X POST http://localhost:8000/score \
  -H 'Content-Type: application/json' \
  -d '{"features": {"amount": 500, "user_txn_count_1h": 8, "device_txn_count_1h": 5, "zip_mismatch": 1, "new_device_for_user_30d": 1, "user_avg_amount_30d": 50, "amount_vs_user_avg": 10}}'

# 6. Batch score
make batch_score START=2024-05-01 END=2024-06-30

# 7. Run drift monitoring
make monitor

# 8. Run tests
make test
```

### Docker

```bash
# Start all services (Postgres, API, trainer, monitor)
make up

# Stop
make down
```

## Project Structure

```
riskshield/
├── app/                    # FastAPI scoring service
│   ├── main.py             # API endpoints
│   ├── model.py            # Model loading & prediction
│   ├── features.py         # On-the-fly feature computation
│   └── explainer.py        # Feature contribution explanations
├── pipelines/              # ML pipelines
│   ├── seed_data.py        # Synthetic fraud data generator
│   ├── features.py         # Feature engineering orchestrator
│   ├── train.py            # Training pipeline (LR + XGBoost + calibration)
│   ├── evaluate.py         # Metrics computation
│   ├── batch_score.py      # Batch scoring pipeline
│   ├── monitor.py          # Drift detection & alerting
│   └── config_loader.py    # Configuration management
├── sql/
│   ├── schema.sql          # Database DDL
│   └── features.sql        # Leakage-safe feature SQL (parameterized CTEs)
├── configs/
│   └── config.yaml         # Single source of truth
├── tests/
│   ├── test_features.py    # Leakage safety tests
│   ├── test_decision.py    # Threshold logic tests
│   ├── test_api.py         # API schema validation
│   ├── test_scoring_determinism.py  # Golden file determinism
│   ├── test_calibration.py # Calibration reasonableness
│   └── load_test.py        # Throughput & latency benchmark
├── artifacts/              # Model, thresholds, metadata (gitignored)
├── reports/                # Metrics JSON (gitignored)
├── monitoring/             # Drift reports (gitignored)
├── out/                    # Scored parquet files (gitignored)
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

## Key Design Decisions

### Leakage-Safe Features
All features use `WHERE event_time < txn_event_time` — no feature can see the outcome of the current transaction or any future transaction. Risk aggregates (e.g., `card_bin_fraud_rate_30d`) use time-cutoff joins to prevent label leakage.

### 3-Way Decision Policy
Instead of binary approve/deny, the system outputs:
- **APPROVE** (score < `t_review`): Low risk, auto-approve
- **REVIEW** (score ∈ [`t_review`, `t_deny`)): Send to manual review queue
- **DENY** (score ≥ `t_deny`): Auto-block

Thresholds are optimized via cost-sensitive grid search on the validation set.

### Probability Calibration
Raw XGBoost scores are calibrated using isotonic regression so that `P(fraud | score=0.3) ≈ 30%`. This ensures thresholds have interpretable meanings.

### Drift Monitoring
- **PSI** (Population Stability Index) per feature
- **KS test** on score distributions
- **Alert rules**: review rate spikes, deny rate spikes, aggregate drift score

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Status, model version, feature version |
| `/score` | POST | Single transaction scoring |
| `/score_batch` | POST | Batch scoring (up to 1000) |
| `/metrics` | GET | Request counts, latency, decision distribution |

### Score Response
```json
{
  "fraud_probability": 0.73,
  "decision": "DENY",
  "reason_codes": [
    {"feature": "amount_vs_user_avg", "value": 10.0, "importance": 0.18},
    {"feature": "user_txn_count_1h", "value": 8, "importance": 0.15}
  ],
  "model_version": "abc1234",
  "threshold_version": "review=0.3,deny=0.7"
}
```

## Production Considerations

- **Retraining**: Schedule weekly retraining with freshly labeled data; compare PR-AUC against current model before promoting
- **Rollback**: Keep previous model artifacts versioned; swap by updating `artifacts/model.pkl` symlink
- **Drift**: Run `make monitor` on a cron schedule; page on PSI > 0.2 or KS > 0.1
- **Adversarial**: Feature engineering is SQL-based and auditable; model explanations expose top risk signals for analyst review
- **Latency**: Single-score p95 < 10ms (in-memory model); batch scoring parallelizable via Parquet
