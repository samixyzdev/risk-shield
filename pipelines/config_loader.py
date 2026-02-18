"""Shared configuration loader."""

import os
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = _ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    # Resolve env-var placeholders in database host
    db = cfg["database"]
    host_raw = db["host"]
    if host_raw.startswith("${") and ":-" in host_raw:
        env_var = host_raw.split(":-")[0][2:]
        default = host_raw.split(":-")[1].rstrip("}")
        db["host"] = os.environ.get(env_var, default)
    return cfg


def get_db_url(cfg: dict | None = None) -> str:
    if cfg is None:
        cfg = load_config()
    db = cfg["database"]
    return f"postgresql://{db['user']}:{db['password']}@{db['host']}:{db['port']}/{db['name']}"


def get_duckdb_path() -> Path:
    return _ROOT / "artifacts" / "riskshield.duckdb"


def artifacts_dir() -> Path:
    d = _ROOT / "artifacts"
    d.mkdir(exist_ok=True)
    return d


def reports_dir() -> Path:
    d = _ROOT / "reports"
    d.mkdir(exist_ok=True)
    return d


def monitoring_dir() -> Path:
    d = _ROOT / "monitoring"
    d.mkdir(exist_ok=True)
    return d


def out_dir() -> Path:
    d = _ROOT / "out"
    d.mkdir(exist_ok=True)
    return d
