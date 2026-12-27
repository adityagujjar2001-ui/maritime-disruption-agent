"""Non-ML comparators. Each returns {horizon: date x port matrix}, indexed by forecast origin."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.features.traffic_features import same_weekday_features


def simple_baselines(wide: pd.DataFrame, horizons: range) -> dict[str, dict[int, pd.DataFrame]]:
    ma7 = wide.rolling(7, min_periods=7).mean()
    ma28 = wide.rolling(28, min_periods=28).mean()
    out: dict[str, dict[int, pd.DataFrame]] = {"seasonal_naive": {}, "seasonal_ma4": {}, "ma7": {}, "ma28": {}}
    for h in horizons:
        sw = same_weekday_features(wide, h)
        out["seasonal_naive"][h] = sw["sw1"]
        out["seasonal_ma4"][h] = sw["sw4"]
        out["ma7"][h] = ma7
        out["ma28"][h] = ma28
    return out


def sarimax_paths(train: pd.Series, full: pd.Series, horizons: range) -> np.ndarray:
    """Airline SARIMAX(0,1,1)(0,1,1,7): parameters from `train`, then filtered causally through `full`.

    Returns an (n_days, n_horizons) array; row t uses observations up to and including day t only.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    spec = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 7))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = SARIMAX(train.to_numpy(), **spec).fit(disp=0, maxiter=60).params
        filtered = SARIMAX(full.to_numpy(), **spec).filter(params).filter_results
    z, t = filtered.design[:, :, 0], filtered.transition[:, :, 0]
    states = filtered.predicted_state[:, 1:]               # a(t+1 | t) for each day t
    out, zt = [], z.copy()
    for h in range(1, max(horizons) + 1):
        if h in horizons:
            out.append((zt @ states)[0])
        zt = zt @ t
    return np.clip(np.column_stack(out), 0, None)
