"""Training pipeline: Logistic Regression baseline + XGBoost with calibration."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from pipelines.config_loader import artifacts_dir, load_config, reports_dir
from pipelines.evaluate import compute_metrics, find_fpr_at_recall, optimize_thresholds

FEATURE_COLS = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "user_txn_count_1h",
    "user_txn_count_24h",
    "user_txn_count_7d",
    "device_txn_count_1h",
    "device_txn_count_24h",
    "device_txn_count_7d",
    "user_distinct_devices_30d",
    "user_avg_amount_30d",
    "user_max_amount_30d",
    "amount_vs_user_avg",
    "zip_mismatch",
    "new_device_for_user_30d",
    "new_email_domain_for_user_90d",
    "card_bin_fraud_rate_30d",
    "email_domain_risk_30d",
]


def _get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _data_hash(df: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:12]


def train():
    cfg = load_config()
    art = artifacts_dir()
    rep = reports_dir()

    # Load features
    feat_path = art / "features.parquet"
    print(f"Loading features from {feat_path}...")
    df = pd.read_parquet(feat_path)
    df["event_time"] = pd.to_datetime(df["event_time"])

    # Time-based splits
    train_end = pd.Timestamp(cfg["splits"]["train_end"])
    valid_end = pd.Timestamp(cfg["splits"]["valid_end"])

    train_df = df[df["event_time"] < train_end]
    valid_df = df[(df["event_time"] >= train_end) & (df["event_time"] < valid_end)]
    test_df = df[df["event_time"] >= valid_end]

    print(f"Train: {len(train_df)} (fraud={train_df['is_fraud'].mean():.4f})")
    print(f"Valid: {len(valid_df)} (fraud={valid_df['is_fraud'].mean():.4f})")
    print(f"Test:  {len(test_df)} (fraud={test_df['is_fraud'].mean():.4f})")

    X_train = train_df[FEATURE_COLS].values.astype(np.float64)
    y_train = train_df["is_fraud"].astype(int).values
    X_valid = valid_df[FEATURE_COLS].values.astype(np.float64)
    y_valid = valid_df["is_fraud"].astype(int).values
    X_test = test_df[FEATURE_COLS].values.astype(np.float64)
    y_test = test_df["is_fraud"].astype(int).values

    # Handle NaN
    X_train = np.nan_to_num(X_train, 0)
    X_valid = np.nan_to_num(X_valid, 0)
    X_test = np.nan_to_num(X_test, 0)

    # --- Baseline: Logistic Regression ---
    print("\n--- Baseline: Logistic Regression ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(C=cfg["model"]["baseline"]["C"], max_iter=1000, class_weight="balanced")
    lr.fit(X_train_scaled, y_train)
    lr_prob = lr.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = compute_metrics(y_test, lr_prob)
    print(f"  PR-AUC: {lr_metrics['pr_auc']:.4f}, ROC-AUC: {lr_metrics['roc_auc']:.4f}")

    # --- Main: XGBoost ---
    print("\n--- XGBoost ---")
    xgb_cfg = cfg["model"]["xgboost"]
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    xgb = XGBClassifier(
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        subsample=xgb_cfg["subsample"],
        colsample_bytree=xgb_cfg["colsample_bytree"],
        min_child_weight=xgb_cfg["min_child_weight"],
        scale_pos_weight=scale_pos_weight,
        eval_metric=xgb_cfg["eval_metric"],
        early_stopping_rounds=xgb_cfg["early_stopping_rounds"],
        random_state=42,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

    xgb_prob_raw = xgb.predict_proba(X_test)[:, 1]
    xgb_metrics_raw = compute_metrics(y_test, xgb_prob_raw)
    print(f"  PR-AUC: {xgb_metrics_raw['pr_auc']:.4f}, ROC-AUC: {xgb_metrics_raw['roc_auc']:.4f}")

    # --- Calibration ---
    print("\n--- Calibrating probabilities ---")
    cal_xgb = CalibratedClassifierCV(xgb, method=cfg["model"]["calibration"]["method"], cv="prefit")
    cal_xgb.fit(X_valid, y_valid)

    xgb_prob = cal_xgb.predict_proba(X_test)[:, 1]
    xgb_metrics = compute_metrics(y_test, xgb_prob)
    print(f"  Calibrated PR-AUC: {xgb_metrics['pr_auc']:.4f}, ROC-AUC: {xgb_metrics['roc_auc']:.4f}")

    # --- Threshold optimization ---
    print("\n--- Optimizing thresholds ---")
    costs = cfg["costs"]
    optimal = optimize_thresholds(
        y_valid, cal_xgb.predict_proba(X_valid)[:, 1],
        cost_fn=costs["false_negative"],
        cost_fp=costs["false_positive"],
        cost_review=costs["review_cost"],
    )
    print(f"  Optimal: t_review={optimal['t_review']}, t_deny={optimal['t_deny']}, cost={optimal['cost']:.2f}")

    # Also find FPR at 90% recall
    fpr_at_recall = find_fpr_at_recall(y_test, xgb_prob, target_recall=0.90)
    print(f"  FPR@90% recall: {fpr_at_recall['fpr']:.4f} (threshold={fpr_at_recall['threshold']:.4f})")

    # Compute test metrics at optimal threshold
    test_metrics_review = compute_metrics(y_test, xgb_prob, threshold=optimal["t_review"])
    test_metrics_deny = compute_metrics(y_test, xgb_prob, threshold=optimal["t_deny"])

    # --- Save artifacts ---
    print("\n--- Saving artifacts ---")

    # Model
    joblib.dump(cal_xgb, art / "model.pkl")
    joblib.dump(scaler, art / "scaler.pkl")
    joblib.dump(FEATURE_COLS, art / "feature_cols.pkl")
    print(f"  Model saved to {art / 'model.pkl'}")

    # Feature importances
    importances = dict(zip(FEATURE_COLS, [float(x) for x in xgb.feature_importances_]))
    with open(art / "feature_importances.json", "w") as f:
        json.dump(importances, f, indent=2)

    # Thresholds
    thresholds = {
        "t_review": optimal["t_review"],
        "t_deny": optimal["t_deny"],
        "optimized_cost": optimal["cost"],
    }
    with open(art / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"  Thresholds saved to {art / 'thresholds.json'}")

    # Metrics
    all_metrics = {
        "baseline_lr": lr_metrics,
        "xgboost_raw": xgb_metrics_raw,
        "xgboost_calibrated": xgb_metrics,
        "test_at_t_review": test_metrics_review,
        "test_at_t_deny": test_metrics_deny,
        "fpr_at_recall_90": fpr_at_recall,
        "optimal_thresholds": optimal,
    }
    with open(rep / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Metrics saved to {rep / 'metrics.json'}")

    # Run metadata
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_hash": _get_git_hash(),
        "data_hash": _data_hash(df),
        "feature_version": "v1",
        "model_type": "xgboost_calibrated",
        "train_size": len(train_df),
        "valid_size": len(valid_df),
        "test_size": len(test_df),
        "feature_cols": FEATURE_COLS,
    }
    with open(art / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nTraining complete!")
    return cal_xgb, thresholds, all_metrics


if __name__ == "__main__":
    train()
