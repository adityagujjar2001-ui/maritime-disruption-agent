"""Load, validate and persist the traffic table. The static CSV is a fallback, never 'current'."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import DATA_PROCESSED, STATIC_CSV, chokepoints

REQUIRED = ["date", "portid", "portname", "n_container", "n_dry_bulk", "n_general_cargo", "n_roro", "n_tanker",
            "n_cargo", "n_total", "capacity_container", "capacity_dry_bulk", "capacity_general_cargo",
            "capacity_roro", "capacity_tanker", "capacity_cargo", "capacity"]
NUMERIC = REQUIRED[3:]
STORE = DATA_PROCESSED / "traffic.parquet"
STORE_META = DATA_PROCESSED / "traffic_meta.json"


class SchemaError(ValueError):
    """The upstream table no longer looks the way the pipeline expects."""


@dataclass
class TrafficValidation:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalise(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise SchemaError(f"Missing traffic columns: {missing}")
    df = raw[REQUIRED].copy()
    if pd.api.types.is_numeric_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], unit="ms")
    else:
        df["date"] = pd.to_datetime(df["date"].astype(str).str.slice(0, 10).str.replace("/", "-"), format="%Y-%m-%d")
    df["date"] = df["date"].dt.normalize().astype("datetime64[ns]")
    df["portname"] = df["portname"].astype(str).str.strip()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df.sort_values(["portname", "date"]).reset_index(drop=True)


def validate(df: pd.DataFrame) -> TrafficValidation:
    err, warn = [], []
    expected = {c["portname"]: c["portid"] for c in chokepoints()}
    found = df.groupby("portname")["portid"].agg(lambda s: sorted(set(s))).to_dict()
    for name, pid in expected.items():
        if name not in found:
            err.append(f"{name}: no rows")
        elif found[name] != [pid]:
            err.append(f"{name}: portid {found[name]} but config says {pid}")
    sub = df[df["portname"].isin(expected)]
    if sub.duplicated(["portname", "date"]).any():
        err.append("Duplicate portname x date rows")
    if sub[NUMERIC].isna().any().any():
        err.append("Missing numeric values")
    if (sub[NUMERIC] < 0).any().any():
        err.append("Negative counts or volumes")
    parts = sub[["n_container", "n_dry_bulk", "n_general_cargo", "n_roro", "n_tanker"]].sum(axis=1)
    if (parts != sub["n_total"]).any():
        warn.append("n_total is not the sum of its five ship types on some rows")
    for name, g in sub.groupby("portname"):
        gaps = (g["date"].max() - g["date"].min()).days + 1 - len(g)
        if gaps:
            warn.append(f"{name}: {gaps} missing calendar days")
    if sub.groupby("portname")["date"].max().nunique() > 1:
        warn.append("Chokepoints end on different dates")
    return TrafficValidation(ok=not err, errors=err, warnings=warn)


def load_static() -> tuple[pd.DataFrame, dict]:
    df = normalise(pd.read_csv(STATIC_CSV))
    return df, {"source": "static_csv", "source_url": None, "fetched_at": None,
                "latest_observation": str(df["date"].max().date()), "rows": len(df)}


def load_traffic(store: Path | None = None, meta: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """The refreshed store when present, otherwise the CSV that came with the project."""
    store, meta = store or STORE, meta or STORE_META
    if store.exists() and meta.exists():
        return pd.read_parquet(store), json.loads(meta.read_text())
    return load_static()


def save_traffic(df: pd.DataFrame, source: str, source_url: str, extra: dict | None = None,
                 store: Path | None = None, meta: Path | None = None) -> dict:
    store, meta = store or STORE, meta or STORE_META
    check = validate(df)
    if not check.ok:
        raise SchemaError("; ".join(check.errors))
    store.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(store, index=False)
    info = {"source": source, "source_url": source_url,
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "latest_observation": str(df["date"].max().date()), "rows": len(df),
            "validation_warnings": check.warnings} | (extra or {})
    meta.write_text(json.dumps(info, indent=2))
    return info


def age_days(latest_observation: str, today: date) -> int:
    return (today - date.fromisoformat(latest_observation)).days
