"""On-the-fly feature computation from DB for raw input mode."""

import duckdb
import numpy as np

from pipelines.config_loader import get_duckdb_path


def compute_features_for_txn(
    user_id: str,
    amount: float,
    device_id: str,
    email: str,
    billing_zip: str,
    shipping_zip: str,
    event_time: str,
    card_bin: str,
) -> dict[str, float]:
    """Compute all features for a single transaction from the database."""
    con = duckdb.connect(str(get_duckdb_path()), read_only=True)
    et = event_time

    features = {}
    features["amount"] = amount

    # Time features
    from datetime import datetime
    ts = datetime.fromisoformat(et) if isinstance(et, str) else et
    features["hour_of_day"] = ts.hour
    features["day_of_week"] = ts.weekday()

    # Velocity — user
    for window, col in [("1 hour", "user_txn_count_1h"), ("24 hours", "user_txn_count_24h"), ("7 days", "user_txn_count_7d")]:
        r = con.execute(
            f"SELECT COUNT(*) FROM transactions WHERE user_id = ? AND event_time < ? AND event_time >= ? - INTERVAL '{window}'",
            [user_id, et, et],
        ).fetchone()
        features[col] = r[0] if r else 0

    # Velocity — device
    for window, col in [("1 hour", "device_txn_count_1h"), ("24 hours", "device_txn_count_24h"), ("7 days", "device_txn_count_7d")]:
        r = con.execute(
            f"SELECT COUNT(*) FROM transactions WHERE device_id = ? AND event_time < ? AND event_time >= ? - INTERVAL '{window}'",
            [device_id, et, et],
        ).fetchone()
        features[col] = r[0] if r else 0

    # Profile
    r = con.execute(
        "SELECT COUNT(DISTINCT device_id), COALESCE(AVG(amount), 0), COALESCE(MAX(amount), 0) "
        "FROM transactions WHERE user_id = ? AND event_time < ? AND event_time >= ? - INTERVAL '30 days'",
        [user_id, et, et],
    ).fetchone()
    features["user_distinct_devices_30d"] = r[0] if r else 0
    features["user_avg_amount_30d"] = float(r[1]) if r else 0.0
    features["user_max_amount_30d"] = float(r[2]) if r else 0.0
    features["amount_vs_user_avg"] = (
        amount / features["user_avg_amount_30d"] if features["user_avg_amount_30d"] > 0 else 0.0
    )

    # Mismatch
    features["zip_mismatch"] = 1 if billing_zip != shipping_zip else 0

    r = con.execute(
        "SELECT COUNT(*) FROM transactions WHERE user_id = ? AND device_id = ? AND event_time < ? AND event_time >= ? - INTERVAL '30 days'",
        [user_id, device_id, et, et],
    ).fetchone()
    features["new_device_for_user_30d"] = 1 if (r is None or r[0] == 0) else 0

    email_domain = email.split("@")[1] if "@" in email else ""
    r = con.execute(
        "SELECT COUNT(*) FROM transactions WHERE user_id = ? AND email LIKE ? AND event_time < ? AND event_time >= ? - INTERVAL '90 days'",
        [user_id, f"%@{email_domain}", et, et],
    ).fetchone()
    features["new_email_domain_for_user_90d"] = 1 if (r is None or r[0] == 0) else 0

    # Risk aggregates
    r = con.execute(
        "SELECT AVG(CASE WHEN is_fraud THEN 1.0 ELSE 0.0 END) FROM transactions WHERE card_bin = ? AND event_time < ? AND event_time >= ? - INTERVAL '30 days'",
        [card_bin, et, et],
    ).fetchone()
    features["card_bin_fraud_rate_30d"] = float(r[0]) if r and r[0] is not None else 0.0

    r = con.execute(
        "SELECT AVG(CASE WHEN is_fraud THEN 1.0 ELSE 0.0 END) FROM transactions WHERE email LIKE ? AND event_time < ? AND event_time >= ? - INTERVAL '30 days'",
        [f"%@{email_domain}", et, et],
    ).fetchone()
    features["email_domain_risk_30d"] = float(r[0]) if r and r[0] is not None else 0.0

    con.close()
    return features
