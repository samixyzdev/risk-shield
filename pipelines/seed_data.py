"""Generate realistic synthetic fraud data and load into DuckDB (local) or Postgres."""

import hashlib
import uuid
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd

from pipelines.config_loader import get_duckdb_path, load_config, artifacts_dir

_RNG = np.random.default_rng(42)

MERCHANT_CATEGORIES = [
    "electronics", "grocery", "clothing", "travel", "dining",
    "gas_station", "online_marketplace", "subscription", "jewelry", "gaming",
]
EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com",
    "protonmail.com", "aol.com", "mail.com",
]
FRAUD_DOMAINS = ["tempmail.xyz", "throwaway.io", "fakeinbox.net"]
ZIP_CODES = [f"{z:05d}" for z in _RNG.integers(10000, 99999, size=200)]


def _uuid() -> str:
    return uuid.uuid4().hex[:16]


def _generate_users(n_users: int) -> pd.DataFrame:
    users = []
    for i in range(n_users):
        uid = f"U{i:06d}"
        home_zip = _RNG.choice(ZIP_CODES)
        primary_device = f"D{_RNG.integers(0, 50000):06d}"
        email_domain = _RNG.choice(EMAIL_DOMAINS)
        email = f"user{i}@{email_domain}"
        card_bin = f"{_RNG.integers(400000, 599999)}"
        avg_amount = float(_RNG.lognormal(3.5, 1.0))
        users.append({
            "user_id": uid,
            "home_zip": home_zip,
            "primary_device": primary_device,
            "email": email,
            "email_domain": email_domain,
            "card_bin": card_bin,
            "avg_amount": avg_amount,
        })
    return pd.DataFrame(users)


def _generate_transactions(cfg: dict, users: pd.DataFrame) -> pd.DataFrame:
    n_txn = cfg["data"]["n_transactions"]
    fraud_rate = cfg["data"]["fraud_rate"]
    start = datetime.fromisoformat(cfg["data"]["start_date"])
    end = datetime.fromisoformat(cfg["data"]["end_date"])
    total_seconds = int((end - start).total_seconds())

    n_fraud = int(n_txn * fraud_rate)
    n_legit = n_txn - n_fraud

    records = []

    # --- Legitimate transactions ---
    for _ in range(n_legit):
        user = users.iloc[_RNG.integers(0, len(users))]
        ts = start + timedelta(seconds=int(_RNG.integers(0, total_seconds)))
        amount = max(0.50, float(_RNG.lognormal(np.log(user["avg_amount"]), 0.5)))
        # Occasionally use secondary device (10%)
        device = user["primary_device"] if _RNG.random() > 0.10 else f"D{_RNG.integers(0, 50000):06d}"
        # Shipping zip usually matches billing
        ship_zip = user["home_zip"] if _RNG.random() > 0.05 else _RNG.choice(ZIP_CODES)
        records.append({
            "txn_id": _uuid(),
            "user_id": user["user_id"],
            "amount": round(amount, 2),
            "currency": "USD",
            "card_bin": user["card_bin"],
            "merchant_id": f"M{_RNG.integers(0, 500):04d}",
            "merchant_category": _RNG.choice(MERCHANT_CATEGORIES),
            "device_id": device,
            "ip_address": f"{_RNG.integers(1,255)}.{_RNG.integers(0,255)}.{_RNG.integers(0,255)}.{_RNG.integers(1,255)}",
            "email": user["email"],
            "billing_zip": user["home_zip"],
            "shipping_zip": ship_zip,
            "event_time": ts,
            "is_fraud": False,
        })

    # --- Fraud transactions (inject realistic patterns) ---
    for _ in range(n_fraud):
        user = users.iloc[_RNG.integers(0, len(users))]
        ts = start + timedelta(seconds=int(_RNG.integers(0, total_seconds)))
        fraud_type = _RNG.choice(["velocity", "high_amount", "mismatch", "new_device", "combo"], p=[0.2, 0.2, 0.2, 0.15, 0.25])

        amount = max(5.0, float(_RNG.lognormal(np.log(user["avg_amount"] * 3), 0.8)))
        device = f"D{_RNG.integers(50000, 99999):06d}"  # new device
        ship_zip = _RNG.choice(ZIP_CODES)  # mismatch
        email = user["email"]

        if fraud_type == "velocity":
            # Burst of transactions in short window — add a few extra
            for burst_i in range(int(_RNG.integers(2, 5))):
                records.append({
                    "txn_id": _uuid(),
                    "user_id": user["user_id"],
                    "amount": round(max(5.0, float(_RNG.lognormal(np.log(user["avg_amount"] * 2), 0.6))), 2),
                    "currency": "USD",
                    "card_bin": user["card_bin"],
                    "merchant_id": f"M{_RNG.integers(0, 500):04d}",
                    "merchant_category": _RNG.choice(MERCHANT_CATEGORIES),
                    "device_id": device,
                    "ip_address": f"{_RNG.integers(1,255)}.{_RNG.integers(0,255)}.{_RNG.integers(0,255)}.{_RNG.integers(1,255)}",
                    "email": email,
                    "billing_zip": user["home_zip"],
                    "shipping_zip": ship_zip,
                    "event_time": ts + timedelta(minutes=int(_RNG.integers(1, 30))),
                    "is_fraud": True,
                })
        elif fraud_type == "combo":
            email = f"temp{_RNG.integers(0,9999)}@{_RNG.choice(FRAUD_DOMAINS)}"

        records.append({
            "txn_id": _uuid(),
            "user_id": user["user_id"],
            "amount": round(amount, 2),
            "currency": "USD",
            "card_bin": user["card_bin"],
            "merchant_id": f"M{_RNG.integers(0, 500):04d}",
            "merchant_category": _RNG.choice(MERCHANT_CATEGORIES),
            "device_id": device,
            "ip_address": f"{_RNG.integers(1,255)}.{_RNG.integers(0,255)}.{_RNG.integers(0,255)}.{_RNG.integers(1,255)}",
            "email": email,
            "billing_zip": user["home_zip"],
            "shipping_zip": ship_zip,
            "event_time": ts,
            "is_fraud": True,
        })

    df = pd.DataFrame(records)
    df["event_time"] = pd.to_datetime(df["event_time"])
    df = df.sort_values("event_time").reset_index(drop=True)
    return df


def _generate_chargebacks(txns: pd.DataFrame) -> pd.DataFrame:
    fraud_txns = txns[txns["is_fraud"]].copy()
    # 80% of fraud gets a chargeback report 1-30 days later
    reported = fraud_txns.sample(frac=0.8, random_state=42)
    records = []
    for _, row in reported.iterrows():
        delay = timedelta(days=int(_RNG.integers(1, 30)))
        records.append({
            "chargeback_id": _uuid(),
            "txn_id": row["txn_id"],
            "reported_time": row["event_time"] + delay,
            "reason_code": _RNG.choice(["fraud", "unauthorized", "not_received", "duplicate"]),
        })
    return pd.DataFrame(records)


def _generate_user_events(txns: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, user in users.iterrows():
        user_txns = txns[txns["user_id"] == user["user_id"]]
        if user_txns.empty:
            continue
        first_txn = user_txns["event_time"].min()
        # Login events
        n_logins = int(_RNG.integers(1, 10))
        for _ in range(n_logins):
            ts = first_txn - timedelta(days=int(_RNG.integers(0, 60)))
            records.append({
                "event_id": _uuid(),
                "user_id": user["user_id"],
                "event_type": "login",
                "device_id": user["primary_device"],
                "ip_address": f"{_RNG.integers(1,255)}.{_RNG.integers(0,255)}.{_RNG.integers(0,255)}.{_RNG.integers(1,255)}",
                "event_time": ts,
            })
    # Limit to ~50K events for manageability
    df = pd.DataFrame(records)
    if len(df) > 50000:
        df = df.sample(50000, random_state=42)
    return df


def seed(use_postgres: bool = False):
    cfg = load_config()
    print("Generating users...")
    users = _generate_users(cfg["data"]["n_users"])

    print("Generating transactions...")
    txns = _generate_transactions(cfg, users)
    print(f"  Total transactions: {len(txns)}")
    print(f"  Fraud count: {txns['is_fraud'].sum()} ({txns['is_fraud'].mean():.2%})")

    print("Generating chargebacks...")
    cbs = _generate_chargebacks(txns)
    print(f"  Chargebacks: {len(cbs)}")

    print("Generating user events...")
    events = _generate_user_events(txns, users)
    print(f"  User events: {len(events)}")

    # Store in DuckDB for local dev
    db_path = str(get_duckdb_path())
    print(f"Loading into DuckDB at {db_path}...")
    con = duckdb.connect(db_path)

    # Create tables from schema
    schema_sql = (artifacts_dir().parent / "sql" / "schema.sql").read_text()
    # DuckDB-compatible: strip Postgres-specific IF NOT EXISTS on indexes, adapt types
    for stmt in schema_sql.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        # Adapt NUMERIC to DOUBLE for DuckDB
        stmt = stmt.replace("NUMERIC(12, 2)", "DOUBLE")
        # Remove REFERENCES clause (DuckDB handles differently)
        if "REFERENCES" in stmt and "CREATE TABLE" in stmt:
            import re
            stmt = re.sub(r"REFERENCES\s+\w+\(\w+\)", "", stmt)
        try:
            con.execute(stmt)
        except Exception:
            pass  # indexes may already exist

    con.execute("DELETE FROM transactions")
    con.execute("DELETE FROM chargebacks")
    con.execute("DELETE FROM user_events")

    con.execute("INSERT INTO transactions SELECT * FROM txns")
    con.execute("INSERT INTO chargebacks SELECT * FROM cbs")
    con.execute("INSERT INTO user_events SELECT * FROM events")

    print(f"DuckDB seeded: {con.execute('SELECT count(*) FROM transactions').fetchone()[0]} txns")
    con.close()
    print("Done.")


if __name__ == "__main__":
    seed()
