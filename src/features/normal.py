"""What counts as 'normal' for a chokepoint, as known on a given origin day.

normal(day) = median of the trailing 365 observed days x a weekday factor from the same window.

Why a trailing year: it needs no event catalogue, uses no future data, and lets a rerouting that lasts for years
(Suez, Bab el-Mandeb after December 2023) settle into a new normal instead of holding the index high for ever.
The cost is that a long disruption fades from the score. `structural_reference` keeps that visible: it is the
highest trailing-year median ever seen, so 'near this year's normal but 55% below its old level' can be reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 365


def normal_level(wide: pd.DataFrame) -> pd.DataFrame:
    return wide.rolling(WINDOW, min_periods=180).median()


def structural_reference(wide: pd.DataFrame) -> pd.DataFrame:
    return wide.rolling(WINDOW, min_periods=WINDOW).median().cummax()


def weekday_factors(history: pd.Series) -> dict[int, float]:
    """Each weekday's share of its own surrounding week, limited to 0.7..1.3.

    Comparing a day with the seven days around it, not with the yearly mean, keeps a mid-year collapse or recovery
    from being mistaken for a weekday pattern. `history` must already end at the origin.
    """
    around = history.rolling(7, center=True, min_periods=7).mean()
    ok = around.notna()
    totals = pd.DataFrame({"y": history[ok], "m": around[ok]}).groupby(history.index[ok].dayofweek).sum()
    return {d: float(np.clip(r["y"] / r["m"], 0.7, 1.3)) if r["m"] > 0 else 1.0 for d, r in totals.iterrows()}


def normal_for(wide: pd.DataFrame, origin: pd.Timestamp, targets: pd.DatetimeIndex, port: str) -> np.ndarray:
    """Normal value for each target day, using only observations up to and including `origin`."""
    hist = wide.loc[:origin, port].tail(WINDOW)
    level = float(hist.median())
    f = weekday_factors(hist) if len(hist) >= 180 else {}
    return np.array([level * f.get(t.dayofweek, 1.0) for t in targets])
