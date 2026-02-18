"""Monitoring & drift detection: PSI, KS test, performance tracking."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from pipelines.config_loader import artifacts_dir, load_config, monitoring_dir, out_dir
from pipelines.train import FEATURE_COLS

EPSILON = 1e-6


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    breakpoints = np.unique(breakpoints)

    exp_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected) + EPSILON
    act_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual) + EPSILON

    psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
    return float(psi)


def compute_category_shift(expected: pd.Series, actual: pd.Series) -> dict:
    """Frequency shift for categorical features."""
    exp_freq = expected.value_counts(normalize=True)
    act_freq = actual.value_counts(normalize=True)
    all_cats = set(exp_freq.index) | set(act_freq.index)
    shifts = {}
    for cat in all_cats:
        e = exp_freq.get(cat, 0.0)
        a = act_freq.get(cat, 0.0)
        shifts[str(cat)] = {"expected": round(float(e), 4), "actual": round(float(a), 4), "delta": round(float(a - e), 4)}
    return shifts


def run_monitoring():
    cfg = load_config()
    art = artifacts_dir()
    mon = monitoring_dir()
    thresholds = cfg["monitoring"]

    # Load training features as baseline
    train_path = art / "features.parquet"
    if not train_path.exists():
        print("No training features found. Run 'make features' first.")
        return

    train_df = pd.read_parquet(train_path)
    train_df["event_time"] = pd.to_datetime(train_df["event_time"])
    train_end = pd.Timestamp(cfg["splits"]["train_end"])
    baseline = train_df[train_df["event_time"] < train_end]

    # Load most recent scored batch as "recent"
    scored_files = sorted(out_dir().glob("scored_*.parquet"))
    if not scored_files:
        # Fall back to test split
        recent = train_df[train_df["event_time"] >= pd.Timestamp(cfg["splits"]["valid_end"])]
        source = "test_split"
    else:
        recent = pd.read_parquet(scored_files[-1])
        source = str(scored_files[-1].name)

    print(f"Baseline: {len(baseline)} rows, Recent ({source}): {len(recent)} rows")

    if recent.empty or baseline.empty:
        print("Insufficient data for monitoring.")
        return

    # --- PSI for numeric features ---
    numeric_features = [c for c in FEATURE_COLS if c in baseline.columns and c in recent.columns]
    psi_results = {}
    for feat in numeric_features:
        base_vals = baseline[feat].dropna().values.astype(float)
        recent_vals = recent[feat].dropna().values.astype(float)
        if len(base_vals) > 10 and len(recent_vals) > 10:
            psi = compute_psi(base_vals, recent_vals)
            psi_results[feat] = round(psi, 6)

    # --- Category shift ---
    cat_features = ["zip_mismatch", "new_device_for_user_30d", "new_email_domain_for_user_90d"]
    cat_shifts = {}
    for feat in cat_features:
        if feat in baseline.columns and feat in recent.columns:
            cat_shifts[feat] = compute_category_shift(baseline[feat], recent[feat])

    # --- Score distribution shift (KS test) ---
    ks_stat = None
    ks_pvalue = None
    if "fraud_probability" in recent.columns:
        # Compare calibrated model scores
        base_scores = baseline["is_fraud"].astype(float).values  # proxy: use fraud labels
        recent_scores = recent["fraud_probability"].values
        ks_result = stats.ks_2samp(base_scores, recent_scores)
        ks_stat = round(float(ks_result.statistic), 6)
        ks_pvalue = round(float(ks_result.pvalue), 6)

    # --- Performance monitoring (if labels available) ---
    perf = {}
    if "is_fraud" in recent.columns and "fraud_probability" in recent.columns:
        from pipelines.evaluate import compute_metrics
        y_true = recent["is_fraud"].astype(int).values
        y_prob = recent["fraud_probability"].values
        if y_true.sum() > 0:
            perf = compute_metrics(y_true, y_prob)

    # --- Alert rules ---
    alerts = []
    for feat, psi_val in psi_results.items():
        if psi_val > thresholds["psi_threshold"]:
            alerts.append({"type": "psi_drift", "feature": feat, "value": psi_val, "threshold": thresholds["psi_threshold"]})

    if ks_stat and ks_stat > thresholds["ks_threshold"]:
        alerts.append({"type": "score_distribution_shift", "ks_statistic": ks_stat, "threshold": thresholds["ks_threshold"]})

    if "decision" in recent.columns:
        review_rate = (recent["decision"] == "REVIEW").mean()
        deny_rate = (recent["decision"] == "DENY").mean()
        if review_rate > thresholds["review_rate_alert"]:
            alerts.append({"type": "high_review_rate", "value": round(float(review_rate), 4), "threshold": thresholds["review_rate_alert"]})
        if deny_rate > thresholds["deny_rate_alert"]:
            alerts.append({"type": "high_deny_rate", "value": round(float(deny_rate), 4), "threshold": thresholds["deny_rate_alert"]})

    # --- Drift score (aggregate) ---
    psi_values = list(psi_results.values())
    drift_score = float(np.mean(psi_values)) if psi_values else 0.0
    if drift_score > thresholds["drift_score_alert"]:
        alerts.append({"type": "aggregate_drift", "drift_score": round(drift_score, 6), "threshold": thresholds["drift_score_alert"]})

    # --- Save report ---
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline_size": len(baseline),
        "recent_size": len(recent),
        "recent_source": source,
        "psi": psi_results,
        "category_shifts": cat_shifts,
        "ks_test": {"statistic": ks_stat, "pvalue": ks_pvalue},
        "performance": perf,
        "drift_score": round(drift_score, 6),
        "alerts": alerts,
    }

    report_path = mon / "drift_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Drift report saved to {report_path}")

    # --- Summary markdown ---
    lines = ["# Drift Monitoring Report", f"Generated: {report['timestamp']}", ""]
    lines.append(f"## Data: {len(baseline)} baseline, {len(recent)} recent ({source})")
    lines.append("")
    lines.append("## Feature PSI")
    for feat, psi_val in sorted(psi_results.items(), key=lambda x: -x[1]):
        flag = " ⚠️" if psi_val > thresholds["psi_threshold"] else ""
        lines.append(f"- {feat}: {psi_val:.4f}{flag}")
    lines.append("")
    if ks_stat is not None:
        lines.append(f"## Score Distribution KS: {ks_stat:.4f} (p={ks_pvalue:.4f})")
    lines.append("")
    if perf:
        lines.append(f"## Performance: PR-AUC={perf.get('pr_auc', 'N/A')}, ROC-AUC={perf.get('roc_auc', 'N/A')}")
    lines.append("")
    lines.append(f"## Drift Score: {drift_score:.4f}")
    lines.append("")
    if alerts:
        lines.append("## Alerts")
        for a in alerts:
            lines.append(f"- **{a['type']}**: {a}")
    else:
        lines.append("## No alerts triggered.")

    summary_path = mon / "drift_summary.md"
    with open(summary_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Summary saved to {summary_path}")
    print(f"Alerts: {len(alerts)}")


if __name__ == "__main__":
    run_monitoring()
