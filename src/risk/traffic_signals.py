"""Observed-traffic signals for the traffic factor, computed the same way live and in the backtest."""
from __future__ import annotations

import pandas as pd

from src.features.normal import normal_level
from src.features.traffic_features import to_wide
from src.risk.scoring import config

FLEETS = ("n_tanker", "n_dry_bulk", "n_total")


def shortfall_7d(wide: pd.DataFrame, normal: pd.DataFrame | None = None) -> pd.DataFrame:
    """1 - (7-day mean / trailing-year median). Positive means below normal."""
    normal = normal_level(wide) if normal is None else normal
    return 1 - wide.rolling(7, min_periods=7).mean() / normal.where(normal > 0)


def signal_panel(traffic: pd.DataFrame, ports: list[str], exclude: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Every signal as a date x port matrix; row t uses data up to t.

    `exclude` (date x port, 1 = catalogued disruption or recovery) is left out when learning each port's normal
    shortfall range. Only past days are ever used, through an expanding quantile shifted by one day.
    """
    c = config()["traffic"]
    cont = to_wide(traffic, "n_container")[ports]
    short = shortfall_7d(cont)
    learn = short if exclude is None else short.where(exclude.reindex_like(short).fillna(0) == 0)
    lo = learn.expanding(min_periods=120).quantile(c["lo_quantile"]).shift(1).ffill().clip(0.05, 0.30).fillna(c["lo_default"])
    below = (short > lo).astype(float).where(short.notna())
    corr = sum((shortfall_7d(to_wide(traffic, f)[ports]) > lo).astype(float) for f in FLEETS) / len(FLEETS)
    return {"recent_shortfall": short, "lo": lo, "corroboration": corr,
            "persistence": below.rolling(c["persistence_days"], min_periods=7).mean(), "container": cont}


def signals_at(panel: dict[str, pd.DataFrame], port: str, day: pd.Timestamp) -> dict[str, float]:
    return {k: float(panel[k].loc[day, port]) for k in ("recent_shortfall", "lo", "corroboration", "persistence")}
