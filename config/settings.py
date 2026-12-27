"""Paths, constants and secret lookup. No secret value is ever written to disk or logged."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # two XGBoost processes otherwise starve each other
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_CACHE = ROOT / "data" / "cache"
ARTIFACTS = ROOT / "models" / "artifacts"
REPORTS = ROOT / "reports"
STATIC_CSV = DATA_RAW / "Daily_Chokepoints_Data.csv"
EVENT_CATALOGUE = DATA_RAW / "disruption_events_recovered.csv"
MANUAL_NOTICES = ROOT / "config" / "manual_notices.yaml"

RANDOM_STATE = 42
REPORT_HORIZON = 7          # days shown to the user
# PortWatch publishes weekly, so the newest observation is 2-8 days old on any normal day.
# Covering the next seven *calendar* days therefore needs horizons up to 8 + 7 = 15; 16 adds a day's slack.
MAX_HORIZON = 16
STALE_AFTER_DAYS = MAX_HORIZON - REPORT_HORIZON   # 9

PRIMARY_TARGET = "n_container"
SUPPORT_TARGETS = ("n_total", "capacity_container")
TARGET_LABELS = {
    "n_container": "container-vessel count",
    "n_total": "all-vessel count",
    # PortWatch metadata: payload x deadweight, i.e. cargo carried, not ship capacity.
    "capacity_container": "container-ship trade volume (estimated metric tons)",
}


def _load_dotenv() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip() if line.lstrip().startswith("#") else line.strip()
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.split(" #", 1)[0].strip().strip("'\""))


_load_dotenv()


def get_secret(name: str, default: str | None = None) -> str | None:
    """Environment / .env first, then Streamlit secrets when running inside Streamlit."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        return st.secrets.get(name, default)  # type: ignore[no-any-return]
    except Exception:
        return default


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


def chokepoints() -> list[dict[str, Any]]:
    return load_yaml("chokepoints.yaml")["chokepoints"]


def chokepoint_names() -> list[str]:
    return [c["portname"] for c in chokepoints()]


def get_chokepoint(portname: str) -> dict[str, Any]:
    for c in chokepoints():
        if c["portname"] == portname:
            return c
    raise KeyError(f"Unknown chokepoint: {portname!r}. Known: {chokepoint_names()}")
