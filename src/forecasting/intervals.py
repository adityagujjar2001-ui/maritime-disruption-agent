"""80% prediction bands from out-of-sample residuals (split conformal, per chokepoint and horizon).

Residuals are divided by sqrt(ma28 + 1), because the scatter of a daily ship count grows with its level.
The pool is the trailing 365 days of residuals whose target day was already observed at the origin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL = 0.80
POOL_DAYS = 365


def scaled_residuals(preds: pd.DataFrame, model: str) -> pd.DataFrame:
    r = (preds["y"] - preds[model]) / np.sqrt(preds["ma28"] + 1.0)
    return preds[["origin", "target_date", "portname", "horizon"]].assign(r=r).dropna()


def quantile_table(res: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    pool = res[(res["target_date"] <= as_of) & (res["target_date"] > as_of - pd.Timedelta(days=POOL_DAYS))]
    tail = (1 - LEVEL) / 2
    q = pool.groupby(["portname", "horizon"])["r"].quantile([tail, 1 - tail]).unstack()
    q.columns = ["lo", "hi"]
    return q.reset_index()


def band(pred: np.ndarray, ma28: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.sqrt(np.asarray(ma28, float) + 1.0)
    return np.clip(pred + lo * s, 0, None), np.clip(pred + hi * s, 0, None)


def rolling_coverage(preds: pd.DataFrame, model: str, start: str) -> pd.DataFrame:
    """Coverage from `start` on, with the quantiles refreshed monthly from past residuals only."""
    res, parts = scaled_residuals(preds, model), []
    sub = preds[preds["origin"] >= pd.Timestamp(start)].dropna(subset=["y"])
    for month, g in sub.groupby(sub["origin"].dt.to_period("M")):
        q = quantile_table(res, month.start_time - pd.Timedelta(days=1))
        g = g.merge(q, on=["portname", "horizon"], how="left")
        g["low"], g["high"] = band(g[model].to_numpy(), g["ma28"].to_numpy(), g["lo"].to_numpy(), g["hi"].to_numpy())
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["covered"] = (out["y"] >= out["low"]) & (out["y"] <= out["high"])
    out["width"] = out["high"] - out["low"]
    return out
