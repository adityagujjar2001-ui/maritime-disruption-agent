"""Point-forecast metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if not len(y):
        return dict(n=0, MAE=np.nan, RMSE=np.nan, WAPE=np.nan, R2=np.nan, bias=np.nan, bias_pct=np.nan)
    e, denom = p - y, np.abs(y).sum()
    ss = ((y - y.mean()) ** 2).sum()
    return dict(n=int(len(y)), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                WAPE=float(100 * np.abs(e).sum() / denom) if denom else np.nan,
                R2=float(1 - (e ** 2).sum() / ss) if ss else np.nan,
                bias=float(e.mean()), bias_pct=float(100 * e.sum() / denom) if denom else np.nan)


def metric_table(preds: pd.DataFrame, by: list[str], models: list[str]) -> pd.DataFrame:
    rows = []
    groups = preds.groupby(by, sort=False) if by else [((), preds)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for m in models:
            rows.append(dict(zip(by, key)) | {"model": m} | point_metrics(g["y"], g[m]))
    return pd.DataFrame(rows)
