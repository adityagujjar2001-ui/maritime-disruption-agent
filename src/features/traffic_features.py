"""Causal traffic features for direct multi-horizon forecasting.

Everything here is indexed by the forecast *origin* D, the last day whose traffic is known. Nothing dated
after D may enter a feature. The notebook's lags 1, 2, 3, 7, 14, 28 are measured from the target day of a
one-step forecast, so measured from the origin they become 0, 1, 2, 6, 13, 27.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ORIGIN_LAGS = (0, 1, 2, 6, 13, 27)
WINDOWS = (7, 14, 28)


def to_wide(traffic: pd.DataFrame, target: str) -> pd.DataFrame:
    """date x portname matrix on a complete daily index (gaps stay NaN, never zero)."""
    wide = traffic.pivot(index="date", columns="portname", values=target).sort_index()
    return wide.asfreq("D").astype(float)


def origin_features(wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Features known at the close of each origin day. Each value has the same shape as `wide`."""
    f: dict[str, pd.DataFrame] = {}
    for k in ORIGIN_LAGS:
        f[f"lag{k}"] = wide.shift(k)
    for w in WINDOWS:
        roll = wide.rolling(w, min_periods=w)
        f[f"ma{w}"] = roll.mean()
        f[f"std{w}"] = roll.std()
    f["med7"] = wide.rolling(7, min_periods=7).median()
    f["med28"] = wide.rolling(28, min_periods=28).median()
    f["ma91"] = wide.rolling(91, min_periods=28).mean()
    return f


def same_weekday_features(wide: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    """Latest known value, and 4-week mean, on the weekday of D + horizon."""
    weeks = int(np.ceil(horizon / 7))
    first = 7 * weeks - horizon                  # days before D; always >= 0
    values = [wide.shift(first + 7 * i) for i in range(4)]
    return {"sw1": values[0], "sw4": sum(values) / 4.0}


def calendar_features(target_dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    dow, doy = target_dates.dayofweek.to_numpy(), target_dates.dayofyear.to_numpy()
    return {
        "sin_dow": np.sin(2 * np.pi * dow / 7), "cos_dow": np.cos(2 * np.pi * dow / 7),
        "sin_doy": np.sin(2 * np.pi * doy / 365.25), "cos_doy": np.cos(2 * np.pi * doy / 365.25),
    }


NOTEBOOK_FEATURES = [f"lag{k}" for k in ORIGIN_LAGS] + [f"{s}{w}" for w in WINDOWS for s in ("ma", "std")]
EXTENDED_FEATURES = NOTEBOOK_FEATURES + ["med7", "med28", "ma91", "sw1", "sw4"]
CALENDAR = ["sin_dow", "cos_dow", "sin_doy", "cos_doy"]


def feature_names(extended: bool, ports: list[str]) -> list[str]:
    return (EXTENDED_FEATURES if extended else NOTEBOOK_FEATURES) + CALENDAR + [f"port_{p}" for p in ports]


def horizon_frame(wide: pd.DataFrame, horizon: int, ports: list[str], only: list[str] | None = None,
                  base: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Long table: one row per origin x port, with features at D, and `y` at D + horizon (NaN if unknown).

    `only` limits the rows to some ports; `base` reuses origin_features(wide) across horizons.
    """
    base = (base or origin_features(wide)) | same_weekday_features(wide, horizon)
    target_dates = wide.index + pd.Timedelta(days=horizon)
    cal = calendar_features(target_dates)
    future = wide.shift(-horizon)
    parts = []
    for p in only or ports:
        d = {name: m[p].to_numpy() for name, m in base.items()}
        d.update(cal)
        d.update({f"port_{q}": np.full(len(wide), int(p == q)) for q in ports})
        part = pd.DataFrame(d)
        part.insert(0, "origin", wide.index)
        part.insert(1, "target_date", target_dates)
        part.insert(2, "portname", p)
        part["y"] = future[p].to_numpy()
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["horizon"] = horizon
    return out
