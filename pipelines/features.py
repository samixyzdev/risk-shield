"""Feature engineering orchestrator — executes leakage-safe SQL and outputs Parquet."""

from pathlib import Path

import duckdb
import pandas as pd

from pipelines.config_loader import get_duckdb_path, load_config, artifacts_dir

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def compute_features(start_time: str, end_time: str) -> pd.DataFrame:
    """Run feature SQL on DuckDB and return DataFrame."""
    db_path = str(get_duckdb_path())
    con = duckdb.connect(db_path, read_only=True)

    sql = (SQL_DIR / "features.sql").read_text()
    # Replace parameters
    sql = sql.replace(":start_time", f"'{start_time}'")
    sql = sql.replace(":end_time", f"'{end_time}'")

    df = con.execute(sql).fetchdf()
    con.close()
    return df


def run():
    cfg = load_config()
    start = cfg["data"]["start_date"]
    end = cfg["data"]["end_date"]

    print(f"Computing features for {start} to {end}...")
    df = compute_features(start, end)

    out_path = artifacts_dir() / "features.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Features saved to {out_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Fraud rate: {df['is_fraud'].mean():.4f}")
    print(f"  Columns: {list(df.columns)}")
    return df


if __name__ == "__main__":
    run()
