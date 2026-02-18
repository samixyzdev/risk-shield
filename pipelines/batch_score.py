"""Batch scoring pipeline: score all transactions in a time range."""

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from pipelines.config_loader import artifacts_dir, load_config, out_dir, reports_dir
from pipelines.features import compute_features
from pipelines.train import FEATURE_COLS


def batch_score(start: str, end: str):
    cfg = load_config()
    art = artifacts_dir()

    print(f"Batch scoring: {start} to {end}")

    # Load model and thresholds
    model = joblib.load(art / "model.pkl")
    with open(art / "thresholds.json") as f:
        thresholds = json.load(f)

    t_review = thresholds["t_review"]
    t_deny = thresholds["t_deny"]

    # Compute features
    print("Computing features...")
    df = compute_features(start, end)
    if df.empty:
        print("No transactions in range.")
        return

    print(f"  {len(df)} transactions")

    X = df[FEATURE_COLS].values.astype(np.float64)
    X = np.nan_to_num(X, 0)

    # Score
    probs = model.predict_proba(X)[:, 1]
    df["fraud_probability"] = probs
    df["decision"] = pd.cut(
        probs,
        bins=[-0.01, t_review, t_deny, 1.01],
        labels=["APPROVE", "REVIEW", "DENY"],
    )

    # Save scored output
    date_tag = start.replace("-", "")
    out_path = out_dir() / f"scored_{date_tag}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Scored output saved to {out_path}")

    # KPIs
    total = len(df)
    approve_rate = (df["decision"] == "APPROVE").mean()
    review_rate = (df["decision"] == "REVIEW").mean()
    deny_rate = (df["decision"] == "DENY").mean()

    kpis = {
        "start": start,
        "end": end,
        "total_transactions": total,
        "approve_rate": round(float(approve_rate), 4),
        "review_rate": round(float(review_rate), 4),
        "deny_rate": round(float(deny_rate), 4),
        "avg_score": round(float(probs.mean()), 6),
        "p95_score": round(float(np.percentile(probs, 95)), 6),
        "score_histogram": {
            f"{lo:.1f}-{hi:.1f}": int(((probs >= lo) & (probs < hi)).sum())
            for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    kpi_path = reports_dir() / f"kpis_{date_tag}.json"
    with open(kpi_path, "w") as f:
        json.dump(kpis, f, indent=2)
    print(f"KPIs saved to {kpi_path}")
    print(f"  Approve: {approve_rate:.2%}, Review: {review_rate:.2%}, Deny: {deny_rate:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    args = parser.parse_args()
    batch_score(args.start, args.end)
