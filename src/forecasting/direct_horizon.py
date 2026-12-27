"""Direct multi-horizon XGBoost: one regressor per horizon, pooled across chokepoints."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import RANDOM_STATE
from src.features.traffic_features import feature_names, horizon_frame, origin_features


def make_regressor(objective: str = "reg:squarederror", **overrides) -> XGBRegressor:
    """The notebook's frozen hyperparameters."""
    params = dict(n_estimators=220, learning_rate=0.05, max_depth=3, min_child_weight=8, subsample=0.85,
                  colsample_bytree=0.80, reg_lambda=8, reg_alpha=0.10, objective=objective,
                  tree_method="hist", max_bin=128, random_state=RANDOM_STATE, n_jobs=2)
    params.update(overrides)
    return XGBRegressor(**params)


@dataclass(frozen=True)
class ModelSpec:
    """How the regressors are built. `anchored` predicts the scaled departure from the 28-day mean,
    (y - ma28) / sqrt(ma28 + 1), so an 8-ship canal and a 90-ship strait carry equal weight."""
    name: str = "xgb_direct_anchored"
    extended: bool = True
    anchored: bool = True
    objective: str = "reg:squarederror"
    pooled_horizon: bool = False
    per_port: bool = False


def _scale(frame: pd.DataFrame) -> np.ndarray:
    return np.sqrt(frame["ma28"].to_numpy() + 1.0)


@dataclass
class DirectForecaster:
    spec: ModelSpec
    ports: list[str]
    horizons: list[int]
    models: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return feature_names(self.spec.extended, self.ports) + (["horizon"] if self.spec.pooled_horizon else [])

    def _fit_one(self, rows: pd.DataFrame) -> XGBRegressor:
        y = rows["y"].to_numpy()
        if self.spec.anchored:
            y = (y - rows["ma28"].to_numpy()) / _scale(rows)
        return make_regressor(self.spec.objective).fit(rows[self.features], y)

    def fit(self, frames: dict[int, pd.DataFrame], cutoff: pd.Timestamp) -> "DirectForecaster":
        """Train on rows whose *target* day is on or before `cutoff`. This is the leakage guard."""
        usable = {h: f[(f["target_date"] <= cutoff)].dropna(subset=self.features_base + ["y"])
                  for h, f in frames.items() if h in self.horizons}
        groups = self.ports if self.spec.per_port else [None]
        for g in groups:
            sub = {h: (f if g is None else f[f["portname"] == g]) for h, f in usable.items()}
            if self.spec.pooled_horizon:
                self.models[(g, None)] = self._fit_one(pd.concat(sub.values(), ignore_index=True))
            else:
                for h, f in sub.items():
                    self.models[(g, h)] = self._fit_one(f)
        return self

    @property
    def features_base(self) -> list[str]:
        return [f for f in self.features if f != "horizon"]

    def predict(self, rows: pd.DataFrame, horizon: int) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        groups = self.ports if self.spec.per_port else [None]
        for g in groups:
            mask = np.ones(len(rows), bool) if g is None else (rows["portname"] == g).to_numpy()
            if not mask.any():
                continue
            sub = rows.loc[mask]
            model = self.models[(g, None if self.spec.pooled_horizon else horizon)]
            p = model.predict(sub[self.features]).astype(float)
            if self.spec.anchored:
                p = p * _scale(sub) + sub["ma28"].to_numpy()
            out[mask] = p
        return np.clip(out, 0, None)


def make_frames(wide: pd.DataFrame, horizons: range | list[int], ports: list[str]) -> dict[int, pd.DataFrame]:
    base = origin_features(wide)
    return {h: horizon_frame(wide, h, ports, base=base) for h in horizons}
