# RiskShield — Project Walkthrough & Deployment Guide

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Deep Dive](#2-architecture-deep-dive)
3. [Repository Structure](#3-repository-structure)
4. [Component Walkthrough](#4-component-walkthrough)
   - 4.1 Configuration
   - 4.2 Synthetic Data Generation
   - 4.3 Feature Engineering
   - 4.4 Model Training
   - 4.5 REST API Scoring Service
   - 4.6 Batch Scoring
   - 4.7 Drift Monitoring
5. [Local Development Setup](#5-local-development-setup)
6. [Docker Deployment](#6-docker-deployment)
7. [Cloud Deployment (AWS)](#7-cloud-deployment-aws)
8. [CI/CD Pipeline](#8-cicd-pipeline)
9. [Testing Strategy](#9-testing-strategy)
10. [Evaluation Results](#10-evaluation-results)
11. [Production Considerations](#11-production-considerations)
12. [Appendix: API Reference](#12-appendix-api-reference)

---

## 1. Project Overview

**RiskShield** is a production-style fraud/risk ML scoring platform built to demonstrate end-to-end machine learning engineering. It covers the full lifecycle from data generation to model serving and monitoring.

### What This Project Demonstrates

| Skill Area | Implementation |
|---|---|
| Feature Engineering | SQL-first, leakage-safe features with time-windowed aggregations |
| ML Training | XGBoost with class imbalance handling, probability calibration, cost-sensitive threshold optimization |
| Model Serving | FastAPI REST API with single and batch scoring endpoints |
| Batch Processing | Time-range batch scoring with KPI aggregation |
| Monitoring | PSI drift detection, KS score distribution tests, automated alerting |
| Infrastructure | Dockerized multi-service architecture, Makefile automation |
| Testing | Unit tests, API schema validation, determinism checks, calibration tests, load testing |

### Tech Stack

- **Language**: Python 3.10+
- **ML**: XGBoost, scikit-learn (calibration, baseline)
- **Data**: DuckDB (local), PostgreSQL (production), Parquet (interchange)
- **API**: FastAPI + Uvicorn
- **Infrastructure**: Docker, Docker Compose, Make
- **Monitoring**: scipy (KS test), numpy (PSI computation)

---

## 2. Architecture Deep Dive

```
                        ┌──────────────────────────┐
                        │      config.yaml         │
                        │  (single source of truth) │
                        └────────────┬─────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         │                           │                           │
         ▼                           ▼                           ▼
┌─────────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│  seed_data.py   │     │    features.sql     │     │   monitor.py     │
│  (Synthetic     │────▶│  (Leakage-safe SQL  │     │  (PSI, KS test,  │
│   Generator)    │     │   CTEs with time    │     │   alert rules)   │
│                 │     │   cutoff joins)     │     │                  │
└────────┬────────┘     └──────────┬──────────┘     └────────▲─────────┘
         │                         │                          │
         ▼                         ▼                          │
┌─────────────────┐     ┌─────────────────────┐              │
│   DuckDB /      │     │  features.parquet   │              │
│   PostgreSQL    │     │  (Training data)    │              │
│                 │     └──────────┬──────────┘              │
└────────┬────────┘                │                          │
         │                         ▼                          │
         │              ┌─────────────────────┐              │
         │              │    train.py         │              │
         │              │  LR baseline        │              │
         │              │  XGBoost + calib.   │              │
         │              │  Threshold optim.   │              │
         │              └──────────┬──────────┘              │
         │                         │                          │
         │                         ▼                          │
         │              ┌─────────────────────┐              │
         │              │  artifacts/         │              │
         │              │  model.pkl          │──────────┐   │
         │              │  thresholds.json    │          │   │
         │              │  feature_cols.pkl   │          │   │
         │              └─────────────────────┘          │   │
         │                                               │   │
         │              ┌─────────────────────┐          │   │
         │              │  FastAPI Service    │◀─────────┘   │
         │              │  POST /score        │              │
         │              │  POST /score_batch  │              │
         │              │  GET  /health       │              │
         │              │  GET  /metrics      │              │
         │              └─────────────────────┘              │
         │                                                   │
         │              ┌─────────────────────┐              │
         └─────────────▶│  batch_score.py     │──────────────┘
                        │  (Time-range batch  │
                        │   scoring + KPIs)   │
                        └─────────────────────┘
```

### Data Flow

1. **Seed** → Synthetic transactions, chargebacks, user events loaded into DuckDB
2. **Features** → SQL CTEs compute 18 leakage-safe features → Parquet file
3. **Train** → Time-based split → XGBoost → Calibration → Threshold optimization → Artifacts
4. **Serve** → FastAPI loads model artifacts → Scores transactions in real-time
5. **Batch** → Scores historical time ranges → KPI reports
6. **Monitor** → Compares training baseline vs. recent batch → Drift alerts

---

## 3. Repository Structure

```
riskshield/
│
├── configs/
│   └── config.yaml              # All hyperparams, windows, thresholds, costs
│
├── sql/
│   ├── schema.sql               # DDL for transactions, chargebacks, user_events
│   └── features.sql             # Leakage-safe feature CTEs (main SQL logic)
│
├── pipelines/
│   ├── config_loader.py         # YAML config + path helpers
│   ├── seed_data.py             # Generates ~100K synthetic transactions
│   ├── features.py              # Orchestrates features.sql → Parquet
│   ├── train.py                 # LR + XGBoost + calibration + threshold optim
│   ├── evaluate.py              # PR-AUC, ROC-AUC, cost metric, FPR@recall
│   ├── batch_score.py           # Scores time-range → Parquet + KPI JSON
│   └── monitor.py               # PSI, KS test, alert rules → drift report
│
├── app/
│   ├── main.py                  # FastAPI endpoints (/score, /health, etc.)
│   ├── model.py                 # Model loading, prediction, decision logic
│   ├── features.py              # On-the-fly feature computation from DB
│   └── explainer.py             # Top-k feature contribution explanations
│
├── tests/
│   ├── test_features.py         # Verifies SQL has no future-timestamp leakage
│   ├── test_decision.py         # Threshold boundary correctness
│   ├── test_api.py              # API schema + response format validation
│   ├── test_scoring_determinism.py  # Same input → same output guarantee
│   ├── test_calibration.py      # Calibrated probabilities are reasonable
│   └── load_test.py             # httpx/asyncio throughput benchmark
│
├── artifacts/                   # Generated: model.pkl, thresholds, metadata
├── reports/                     # Generated: metrics.json, kpis_*.json
├── monitoring/                  # Generated: drift_report.json, drift_summary.md
├── out/                         # Generated: scored_*.parquet
│
├── Dockerfile
├── docker-compose.yml           # db (Postgres), api, trainer, monitor services
├── Makefile                     # All pipeline targets
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 4. Component Walkthrough

### 4.1 Configuration (`configs/config.yaml`)

Every tunable parameter lives in one file. This prevents magic numbers scattered across code.

**Key sections:**

```yaml
data:
  n_transactions: 100000       # Size of synthetic dataset
  fraud_rate: 0.02             # Target fraud prevalence

splits:
  train_end: "2024-04-01"     # Time-based split boundaries
  valid_end: "2024-05-01"     # (no random shuffle — prevents leakage)

model:
  xgboost:
    n_estimators: 300
    max_depth: 6
    learning_rate: 0.05
    # scale_pos_weight computed automatically from class ratio

costs:
  false_negative: 100.0        # Missed fraud costs $100
  false_positive: 5.0          # Blocking a legit user costs $5
  review_cost: 2.0             # Manual review costs $2

monitoring:
  psi_threshold: 0.2           # Alert if PSI exceeds this
  ks_threshold: 0.1            # Alert if KS statistic exceeds this
```

**Design rationale**: A single config file means any team member can understand and modify the system's behavior without reading Python code. It's also auditable for compliance.

---

### 4.2 Synthetic Data Generation (`pipelines/seed_data.py`)

Generates realistic fraud patterns instead of random noise:

| Fraud Type | Pattern | % of Fraud |
|---|---|---|
| **Velocity burst** | 2-5 rapid transactions in < 30 minutes | 20% |
| **High amount** | 3x the user's normal average | 20% |
| **Zip mismatch** | Shipping zip ≠ billing zip | 20% |
| **New device** | Previously unseen device ID | 15% |
| **Combo** | New device + throwaway email domain + zip mismatch + high amount | 25% |

**Legitimate transactions** follow natural patterns:
- Users have consistent average amounts (lognormal distribution)
- 90% of transactions use their primary device
- 95% of transactions have matching billing/shipping zip

**Output tables:**
- `transactions` — 101K rows with 18 fields
- `chargebacks` — 80% of fraud gets reported 1-30 days later
- `user_events` — Login history for user profiling

---

### 4.3 Feature Engineering (`sql/features.sql`)

This is the heart of the system. All features are computed in SQL with **strict leakage prevention**.

**The leakage-safe pattern:**
```sql
-- EVERY subquery uses: t2.event_time < b.event_time
-- This means the feature can only see PAST transactions
(SELECT COUNT(*) FROM transactions t2
 WHERE t2.user_id = b.user_id
   AND t2.event_time < b.event_time              -- ← leakage guard
   AND t2.event_time >= b.event_time - INTERVAL '1 hour')
```

**Feature families (18 features):**

| Family | Features | Purpose |
|---|---|---|
| Velocity | `user_txn_count_1h/24h/7d`, `device_txn_count_1h/24h/7d` | Detects transaction bursts |
| Profile | `user_distinct_devices_30d`, `user_avg_amount_30d`, `user_max_amount_30d` | Establishes normal behavior |
| Amount | `amount`, `amount_vs_user_avg` | Flags unusual transaction sizes |
| Mismatch | `zip_mismatch`, `new_device_for_user_30d`, `new_email_domain_for_user_90d` | Identity inconsistencies |
| Risk Agg | `card_bin_fraud_rate_30d`, `email_domain_risk_30d` | Historical risk signals |
| Temporal | `hour_of_day`, `day_of_week` | Time-of-day patterns |

**Why SQL-first?** SQL features are auditable, reproducible, and can be directly translated to production data warehouses (Snowflake, BigQuery, Redshift). The same SQL runs in DuckDB locally and Postgres in production.

---

### 4.4 Model Training (`pipelines/train.py`)

**Training pipeline steps:**

```
Load features.parquet
        │
        ▼
Time-based split (no random shuffle)
  Train: < 2024-04-01
  Valid: 2024-04-01 to 2024-05-01
  Test:  >= 2024-05-01
        │
        ▼
Baseline: Logistic Regression (with class_weight="balanced")
  → PR-AUC: 0.983
        │
        ▼
Main: XGBoost
  → scale_pos_weight = n_neg / n_pos (handles 2% fraud rate)
  → Early stopping on validation set
  → PR-AUC: 0.980
        │
        ▼
Probability Calibration (isotonic regression)
  → Ensures P(fraud | score=0.3) ≈ 30%
  → Calibrated PR-AUC: 0.975
        │
        ▼
Threshold Optimization (cost-sensitive grid search)
  → Grid over (t_review, t_deny) pairs
  → Minimizes: FN×$100 + FP×$5 + Review×$2
  → Optimal: t_review=0.10, t_deny=0.60
        │
        ▼
Save artifacts:
  model.pkl, thresholds.json, metrics.json, run_metadata.json
```

**Key design decisions:**
- **Time-based split** prevents temporal leakage (future data leaking into training)
- **Calibration** makes probabilities interpretable for threshold-based decisions
- **Cost optimization** aligns the model with business objectives, not just statistical metrics

---

### 4.5 REST API (`app/main.py`)

FastAPI provides auto-generated OpenAPI documentation at `/docs`.

**Endpoints:**

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Returns model version, feature version, status |
| `/score` | POST | Scores a single transaction |
| `/score_batch` | POST | Scores up to 1000 transactions |
| `/metrics` | GET | Request counts, latency stats, decision distribution |

**Scoring modes:**
1. **Pre-computed features** — pass feature dict directly (fastest, for batch pipelines)
2. **Raw input** — pass transaction fields, features computed on-the-fly from DB

**3-way decision policy:**
```
Score < t_review (0.10)  →  APPROVE  (auto-approve, low risk)
Score ∈ [0.10, 0.60)     →  REVIEW   (send to manual review queue)
Score ≥ t_deny (0.60)    →  DENY     (auto-block, high risk)
```

**Response includes explainability:**
```json
{
  "fraud_probability": 0.73,
  "decision": "DENY",
  "reason_codes": [
    {"feature": "amount_vs_user_avg", "value": 10.0, "importance": 0.18},
    {"feature": "new_device_for_user_30d", "value": 1, "importance": 0.15}
  ],
  "model_version": "abc1234",
  "threshold_version": "review=0.1,deny=0.6"
}
```

---

### 4.6 Batch Scoring (`pipelines/batch_score.py`)

Processes historical time ranges for offline analysis:

```bash
make batch_score START=2024-05-01 END=2024-06-30
```

**Outputs:**
- `out/scored_20240501.parquet` — Full scored dataset
- `reports/kpis_20240501.json` — Aggregated KPIs:
  - Approve/Review/Deny rates
  - Average and P95 fraud scores
  - Score histogram (bucketed distribution)

---

### 4.7 Drift Monitoring (`pipelines/monitor.py`)

Compares training data distribution against recent scored data:

| Check | Method | Alert Threshold |
|---|---|---|
| Feature drift | PSI (Population Stability Index) per feature | PSI > 0.2 |
| Score shift | KS two-sample test | KS statistic > 0.1 |
| Review rate | Proportion of REVIEW decisions | > 15% |
| Deny rate | Proportion of DENY decisions | > 10% |
| Aggregate drift | Mean PSI across all features | > 0.25 |

**Outputs:**
- `monitoring/drift_report.json` — Full report with all metrics
- `monitoring/drift_summary.md` — Human-readable summary

---

## 5. Local Development Setup

### Prerequisites
- Python 3.10+
- pip

### Step-by-Step

```bash
# 1. Clone the repository
cd riskshield

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data (creates DuckDB database)
make seed_data
# Output: artifacts/riskshield.duckdb with 101K transactions

# 4. Compute features
make features
# Output: artifacts/features.parquet (101K rows × 22 columns)

# 5. Train model
make train
# Output: artifacts/model.pkl, thresholds.json, reports/metrics.json

# 6. Start API server
make serve
# → API available at http://localhost:8000
# → OpenAPI docs at http://localhost:8000/docs

# 7. Test scoring
curl -X POST http://localhost:8000/score \
  -H 'Content-Type: application/json' \
  -d '{
    "features": {
      "amount": 500,
      "user_txn_count_1h": 8,
      "device_txn_count_1h": 5,
      "zip_mismatch": 1,
      "new_device_for_user_30d": 1,
      "user_avg_amount_30d": 50,
      "amount_vs_user_avg": 10,
      "hour_of_day": 3,
      "day_of_week": 6
    }
  }'

# 8. Batch score a time range
make batch_score START=2024-05-01 END=2024-06-30

# 9. Run monitoring
make monitor

# 10. Run all tests
make test
```

---

## 6. Docker Deployment

### Architecture

Docker Compose orchestrates four services:

```
┌─────────────────────────────────────────────┐
│              docker-compose.yml              │
├───────────┬───────────┬──────────┬──────────┤
│    db     │  trainer  │   api    │ monitor  │
│ Postgres  │ seed +    │ FastAPI  │ drift    │
│   :5432   │ features  │  :8000   │ checks   │
│           │ + train   │          │          │
└───────────┴───────────┴──────────┴──────────┘
```

### Commands

```bash
# Start all services
make up
# This will:
#   1. Start Postgres and wait for healthy
#   2. Run trainer (seed → features → train)
#   3. Start API server on port 8000
#   4. Run monitoring

# Verify
curl http://localhost:8000/health

# View logs
docker compose logs api
docker compose logs trainer

# Stop and clean up
make down
```

### Dockerfile Explained

```dockerfile
FROM python:3.11-slim          # Minimal Python image
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 7. Cloud Deployment (AWS)

### Option A: ECS + Fargate (Recommended)

This is the simplest production path for containerized workloads.

```
┌─────────────────────────────────────────────────────┐
│                      AWS                             │
│                                                      │
│  ┌────────────┐    ┌──────────────────────────────┐ │
│  │    ALB     │───▶│  ECS Fargate Service         │ │
│  │  :443/80   │    │  ┌────────┐  ┌────────┐     │ │
│  └────────────┘    │  │ API    │  │ API    │     │ │
│                    │  │ Task 1 │  │ Task 2 │     │ │
│                    │  └────┬───┘  └────┬───┘     │ │
│                    └───────┼───────────┼─────────┘ │
│                            │           │            │
│                    ┌───────▼───────────▼─────────┐ │
│                    │     RDS PostgreSQL           │ │
│                    │     (or Aurora Serverless)   │ │
│                    └─────────────────────────────┘ │
│                                                      │
│  ┌──────────────────────────────────────────────┐   │
│  │  EventBridge (cron)                           │   │
│  │  → ECS Task: batch_score (daily)              │   │
│  │  → ECS Task: monitor (daily)                  │   │
│  └──────────────────────────────────────────────┘   │
│                                                      │
│  ┌───────────────┐   ┌───────────────────────┐     │
│  │  ECR          │   │  S3                    │     │
│  │  (Container   │   │  (Model artifacts,     │     │
│  │   registry)   │   │   scored parquets,     │     │
│  └───────────────┘   │   drift reports)       │     │
│                       └───────────────────────┘     │
└─────────────────────────────────────────────────────┘
```

**Step-by-step:**

```bash
# 1. Create ECR repository
aws ecr create-repository --repository-name riskshield

# 2. Build and push Docker image
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com

docker build -t riskshield .
docker tag riskshield:latest <account>.dkr.ecr.us-east-1.amazonaws.com/riskshield:latest
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/riskshield:latest

# 3. Create ECS cluster
aws ecs create-cluster --cluster-name riskshield

# 4. Create task definition (see task-definition.json below)
aws ecs register-task-definition --cli-input-json file://deploy/task-definition.json

# 5. Create service with ALB
aws ecs create-service \
  --cluster riskshield \
  --service-name riskshield-api \
  --task-definition riskshield-api \
  --desired-count 2 \
  --launch-type FARGATE \
  --load-balancers targetGroupArn=<arn>,containerName=api,containerPort=8000

# 6. Set up RDS PostgreSQL
aws rds create-db-instance \
  --db-instance-identifier riskshield-db \
  --engine postgres \
  --db-instance-class db.t3.micro \
  --master-username riskshield \
  --master-user-password <password> \
  --allocated-storage 20
```

**Environment variables for ECS:**
```
DB_HOST=riskshield-db.<id>.us-east-1.rds.amazonaws.com
DB_PASSWORD=<from Secrets Manager>
```

### Option B: EC2 + Docker Compose

For simpler setups or budget constraints:

```bash
# On an EC2 instance (t3.medium or larger)
sudo yum install -y docker docker-compose
sudo systemctl start docker

# Clone repo and start
git clone <repo-url> && cd riskshield
docker compose up -d

# Set up Nginx reverse proxy for HTTPS
sudo yum install -y nginx certbot
```

### Option C: Lambda + API Gateway (Serverless)

For intermittent traffic patterns:
- Package model artifacts in a Lambda layer
- API Gateway routes to Lambda function
- Cold start ~3-5s (acceptable for batch, not ideal for real-time)

---

## 8. CI/CD Pipeline

### GitHub Actions Example

```yaml
# .github/workflows/ci.yml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: python -m pipelines.seed_data
      - run: python -m pipelines.features
      - run: python -m pipelines.train
      - run: pytest tests/ -v
      - uses: actions/upload-artifact@v4
        with:
          name: model-artifacts
          path: |
            artifacts/model.pkl
            artifacts/thresholds.json
            reports/metrics.json

  deploy:
    needs: test
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1
      - uses: aws-actions/amazon-ecr-login@v2
      - run: |
          docker build -t riskshield .
          docker tag riskshield:latest ${{ secrets.ECR_URI }}:latest
          docker push ${{ secrets.ECR_URI }}:latest
      - run: |
          aws ecs update-service --cluster riskshield \
            --service riskshield-api --force-new-deployment
```

---

## 9. Testing Strategy

### Test Matrix

| Test File | What It Validates | Run Time |
|---|---|---|
| `test_features.py` | SQL has no future-timestamp leakage; all feature families present | < 1s |
| `test_decision.py` | 3-way threshold logic (APPROVE/REVIEW/DENY) boundary correctness | < 1s |
| `test_api.py` | API response schemas, status codes, batch limits | < 1s |
| `test_scoring_determinism.py` | Same input always produces same output | < 1s |
| `test_calibration.py` | Calibrated probabilities are in [0,1], correlate with actual fraud | ~2s |
| `load_test.py` | P95 latency and throughput under 500 concurrent requests | ~10s |

### Running Tests

```bash
# All tests
make test

# Specific test file
pytest tests/test_api.py -v

# Load test (requires running API server)
make serve &    # start server in background
make load_test  # run load test
```

### Test Results (25/25 passing)

```
tests/test_api.py                      8 passed
tests/test_calibration.py              4 passed
tests/test_decision.py                 7 passed
tests/test_features.py                 3 passed
tests/test_scoring_determinism.py      3 passed
```

---

## 10. Evaluation Results

### Model Performance

| Metric | Logistic Regression (baseline) | XGBoost (raw) | XGBoost (calibrated) |
|---|---|---|---|
| PR-AUC | 0.9831 | 0.9801 | 0.9753 |
| ROC-AUC | 0.9994 | 0.9994 | 0.9989 |

### Operating Point (Calibrated Model)

| Metric | Value |
|---|---|
| FPR @ 90% recall | 0.24% |
| Optimal t_review | 0.10 |
| Optimal t_deny | 0.60 |
| Optimized cost | $608 (on validation set) |

### Batch Scoring KPIs (May-June 2024)

| Decision | Rate |
|---|---|
| APPROVE | 96.26% |
| REVIEW | 0.93% |
| DENY | 2.80% |

### Top Feature Importances

The model identifies these as the strongest fraud signals (from XGBoost feature importances stored in `artifacts/feature_importances.json`).

---

## 11. Production Considerations

### Retraining Strategy
- **Frequency**: Weekly, triggered by new chargeback labels
- **Validation**: New model must beat current model's PR-AUC on holdout set
- **Rollback**: Keep last 3 model versions; swap by updating `model.pkl`

### Monitoring Runbook
1. `make monitor` runs daily via cron/scheduler
2. Check `monitoring/drift_summary.md` for alerts
3. **PSI > 0.2**: Feature distribution shifted — investigate data pipeline changes
4. **KS > 0.1**: Score distribution shifted — may need retraining
5. **Review rate > 15%**: Model may be over-conservative — check thresholds
6. **Deny rate > 10%**: Possible attack pattern — escalate to fraud ops

### Scaling
- **API**: Horizontally scale behind load balancer (stateless)
- **Batch**: Parallelize by time range or partition
- **DB**: Read replicas for feature lookups; write primary for ingestion
- **Model**: ~10ms p95 latency for single score (in-memory model)

### Security
- Model artifacts should be signed/versioned in S3 with access controls
- API should be behind authentication (API key or JWT)
- Database credentials via secrets manager, not config files
- Input validation on all API fields (handled by Pydantic)

### Adversarial Considerations
- Feature engineering is SQL-based and auditable
- Model explanations (reason_codes) help analysts understand decisions
- Regular retraining adapts to evolving fraud patterns
- 3-way decisions route uncertain cases to human review

---

## 12. Appendix: API Reference

### GET /health

**Response:**
```json
{
  "status": "ok",
  "model_version": "abc1234",
  "feature_version": "v1"
}
```

### POST /score

**Request (pre-computed features):**
```json
{
  "features": {
    "amount": 500.0,
    "user_txn_count_1h": 8,
    "device_txn_count_1h": 5,
    "zip_mismatch": 1,
    "new_device_for_user_30d": 1,
    "user_avg_amount_30d": 50.0,
    "amount_vs_user_avg": 10.0,
    "hour_of_day": 3,
    "day_of_week": 6
  }
}
```

**Request (raw transaction — features computed on-the-fly):**
```json
{
  "user_id": "U000123",
  "amount": 500.0,
  "device_id": "D012345",
  "email": "user@gmail.com",
  "billing_zip": "10001",
  "shipping_zip": "90210",
  "event_time": "2024-05-15T14:30:00",
  "card_bin": "411111"
}
```

**Response:**
```json
{
  "fraud_probability": 0.73,
  "decision": "DENY",
  "reason_codes": [
    {"feature": "amount_vs_user_avg", "value": 10.0, "importance": 0.18},
    {"feature": "new_device_for_user_30d", "value": 1.0, "importance": 0.15},
    {"feature": "user_txn_count_1h", "value": 8.0, "importance": 0.12}
  ],
  "model_version": "abc1234",
  "threshold_version": "review=0.1,deny=0.6"
}
```

### POST /score_batch

**Request:**
```json
{
  "transactions": [
    {"amount": 100.0, "user_txn_count_1h": 1, "zip_mismatch": 0},
    {"amount": 999.0, "user_txn_count_1h": 12, "zip_mismatch": 1}
  ]
}
```

**Response:**
```json
{
  "results": [
    {"fraud_probability": 0.02, "decision": "APPROVE"},
    {"fraud_probability": 0.85, "decision": "DENY"}
  ]
}
```

### GET /metrics

**Response:**
```json
{
  "total_requests": 1523,
  "score_requests": 1400,
  "batch_requests": 123,
  "avg_latency_ms": 4.2,
  "decisions": {
    "APPROVE": 1350,
    "REVIEW": 95,
    "DENY": 78
  }
}
```

---

*Document generated for the RiskShield project.*
*For questions or issues, see the repository README.md.*
