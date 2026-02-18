"""Test that feature SQL is leakage-safe: no feature uses future timestamps."""

from pathlib import Path

import pytest

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def test_features_sql_no_future_leakage():
    """Every subquery in features.sql must reference event_time < to prevent leakage."""
    sql = (SQL_DIR / "features.sql").read_text()

    # All correlated subqueries should have "event_time < b.event_time" or equivalent
    # Count subqueries (SELECT ... FROM transactions t2)
    import re
    subqueries = re.findall(r"SELECT.*?FROM\s+transactions\s+t2.*?(?=\)\s+AS|\)\s+THEN)", sql, re.DOTALL)
    assert len(subqueries) > 0, "Should find correlated subqueries"

    for sq in subqueries:
        assert "event_time < b.event_time" in sq or "t2.event_time < b.event_time" in sq, (
            f"Subquery missing leakage guard (event_time < b.event_time):\n{sq[:200]}"
        )


def test_features_sql_has_time_windows():
    """Feature SQL should use time windows (INTERVAL) for lookback."""
    sql = (SQL_DIR / "features.sql").read_text()
    assert "INTERVAL" in sql, "Feature SQL should use INTERVAL for time windows"


def test_features_sql_has_all_feature_families():
    """Feature SQL should compute velocity, profile, mismatch, and risk aggregate features."""
    sql = (SQL_DIR / "features.sql").read_text()
    assert "user_txn_count_1h" in sql
    assert "device_txn_count_1h" in sql
    assert "user_avg_amount_30d" in sql
    assert "zip_mismatch" in sql
    assert "card_bin_fraud_rate_30d" in sql
    assert "email_domain_risk_30d" in sql
