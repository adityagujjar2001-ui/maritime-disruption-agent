"""The notebook's expected-normal + Kalman + channel-score layer, extracted unchanged in logic.

Source: notebooks/reference_portwatch_v5.ipynb, cells 4-14. The maths, constants and weights are the author's.
Only structure changed (functions instead of globals). `tests/test_notebook_parity.py` checks the scores and the
event table against the numbers printed in the notebook.

Scores are direction-agnostic: a surge raises them as much as a slump. They are indices, not probabilities.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.forecasting.direct_horizon import make_regressor

PAIRS = {"system": ("n_total", "capacity"), "container": ("n_container", "capacity_container"),
         "dry_bulk": ("n_dry_bulk", "capacity_dry_bulk"), "tanker": ("n_tanker", "capacity_tanker")}
TARGETS = [t for pair in PAIRS.values() for t in pair]
CHANNELS = [f"{n}_score" for n in PAIRS]
FLEET_CHANNELS = [c for c in CHANNELS if c != "system_score"]
RECOVERY_DAYS, CAL_DAYS, TEST_LOOKBACK = 14, 180, 60
DAY_CAP, EPISODE_BUDGET = 0.05, 0.45


def mark_baseline_exclusions(df: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    flag = pd.Series(0, index=df.index)
    for e in events.itertuples():
        m = df["portname"].eq(e.portname) & df["date"].between(e.onset_date, e.end_date + pd.Timedelta(days=RECOVERY_DAYS))
        flag[m] = 1
    return flag


def _ml_features(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list[str]]:
    o = data.sort_values(["portid", "date"]).copy()
    g = o.groupby("portid")[target]
    for lag in (1, 2, 3, 7, 14, 28):
        o[f"x_lag{lag}"] = g.shift(lag)
    for w in (7, 14, 28):
        o[f"x_ma{w}"] = g.transform(lambda s: s.shift(1).rolling(w, min_periods=w).mean())
        o[f"x_std{w}"] = g.transform(lambda s: s.shift(1).rolling(w, min_periods=w).std())
    dow, doy = o["date"].dt.dayofweek, o["date"].dt.dayofyear
    o["sin_doy"], o["cos_doy"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    o["sin_dow"], o["cos_dow"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    dum = pd.get_dummies(o["portname"], prefix="port", dtype=int)
    o = pd.concat([o, dum], axis=1)
    feats = [c for c in o if c.startswith("x_")] + ["sin_doy", "cos_doy", "sin_dow", "cos_dow"] + list(dum)
    return o.dropna(subset=feats + [target]).copy(), feats


def _causal_iqr_z(frame: pd.DataFrame) -> pd.Series:
    z = pd.Series(np.nan, index=frame.index)
    for _, g in frame.groupby("portname"):
        g = g.sort_values("date")
        prior = g["residual"].where(g["baseline_exclude"].eq(0)).shift(1).rolling(180, min_periods=30)
        med, iqr = prior.median(), prior.quantile(0.75) - prior.quantile(0.25)
        scale = iqr / 1.349
        scale = scale.mask((scale <= 1e-9) | scale.isna(), prior.std()).replace(0, np.nan)
        z.loc[g.index] = (g["residual"] - med) / scale
    return z


def expected_normal(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Yearly refit, one-step-ahead expectation, trained with catalogued disruptions left out."""
    md, feats = _ml_features(df, target)
    parts = []
    for year in range(2020, int(df["date"].dt.year.max()) + 1):
        cut, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        tr = md[(md["date"] < cut) & (md["baseline_exclude"] == 0)]
        te = md[(md["date"] >= cut) & (md["date"] < end)]
        if len(tr) < 1000 or te.empty:
            continue
        o = te[["date", "portname", "baseline_exclude", "x_lag7"]].copy()
        o["actual"] = te[target]
        o["prediction"] = np.clip(make_regressor().fit(tr[feats], tr[target]).predict(te[feats]), 0, None)
        parts.append(o)
    out = pd.concat(parts, ignore_index=True)
    out["residual"] = out["actual"] - out["prediction"]
    out["z"] = _causal_iqr_z(out)
    return out


def _local_level_params(y: np.ndarray) -> tuple[float, float, float, float]:
    d, tiny = np.diff(y), max(np.nanvar(y) * 1e-6, 1e-6)
    vd = float(np.nanvar(d, ddof=1))
    cov = float(np.cov(d[1:], d[:-1], ddof=1)[0, 1])
    r = max(-cov, tiny)
    q = min(max(vd - 2 * r, tiny), max(vd * 2, tiny))
    r = min(r, max(vd * 2, tiny))
    return r, q, float(y[-1]), max(r, tiny)


def _kalman(df: pd.DataFrame, signal: str, prefix: str) -> pd.DataFrame:
    parts, first = [], pd.Timestamp("2020-01-01")
    for port, g in df.dropna(subset=[signal]).sort_values("date").groupby("portname"):
        tr, te = g[g["date"] < first], g[g["date"] >= first]
        r, q, m, P = _local_level_params(tr[signal].to_numpy(float))
        rows = []
        for y in te[signal].to_numpy(float):
            Pp = max(P + q, 1e-9)
            F = max(Pp + r, 1e-9)
            se = math.sqrt(F)
            z = (y - max(0.0, m)) / se
            K = Pp / F
            m, P = m + K * (y - m), (1 - K) * Pp
            rows.append((z, m, se))
        o = pd.DataFrame(rows, columns=["z", "state", "se"])
        o["date"], o["portname"] = te["date"].to_numpy(), port
        o[f"{prefix}_z"] = o["z"]
        for k in (3, 7):
            o[f"{prefix}_shift{k}"] = o["state"].diff(k) / (o["se"].replace(0, np.nan) * np.sqrt(k))
        parts.append(o[["date", "portname", f"{prefix}_z", f"{prefix}_shift3", f"{prefix}_shift7"]])
    return pd.concat(parts, ignore_index=True)


def channel_scores(traffic: pd.DataFrame, events: pd.DataFrame, ports: list[str]) -> pd.DataFrame:
    """One row per port-day from 2020-01-01 with system / container / dry_bulk / tanker scores in 0..1."""
    df = traffic[traffic["portname"].isin(ports)].sort_values(["portid", "date"]).reset_index(drop=True)
    df["baseline_exclude"] = mark_baseline_exclusions(df, events)
    key = ["date", "portname"]
    feat = None
    for t in TARGETS:
        df[f"{t}_roll7"] = df.groupby("portid")[t].transform(lambda s: s.rolling(7, min_periods=7).mean())
        piece = expected_normal(df, t)[key + ["z"]].rename(columns={"z": f"ml_{t}_z"})
        for sig, pre in ((t, f"kd_{t}"), (f"{t}_roll7", f"kr_{t}")):
            piece = piece.merge(_kalman(df, sig, pre), on=key)
        feat = piece if feat is None else feat.merge(piece, on=key)
    feat = feat.merge(df[key + ["baseline_exclude"]], on=key).sort_values(["portname", "date"]).reset_index(drop=True)

    def clean(cols: list[str]) -> pd.DataFrame:
        return feat[cols].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-4, 4)

    for name, (a, b) in PAIRS.items():
        z = clean([f"{p}_{t}_z" for p in ("ml", "kd", "kr") for t in (a, b)])
        today = z.abs().mean(axis=1) / 4
        agree = np.maximum((z < -1.5).mean(axis=1), (z > 1.5).mean(axis=1))
        persist = {w: today.groupby(feat["portname"]).transform(lambda s: s.rolling(w, min_periods=1).mean()) for w in (3, 7)}
        shift = {k: clean([f"{p}_{t}_shift{k}" for p in ("kd", "kr") for t in (a, b)]).abs().mean(axis=1) / 4 for k in (3, 7)}
        feat[f"{name}_score"] = (0.25 * today.clip(0, 1) + 0.15 * agree + 0.20 * persist[3] + 0.20 * persist[7]
                                 + 0.10 * shift[3] + 0.10 * shift[7]).clip(0, 1)
        feat[f"{name}_direction"] = np.sign(z.mean(axis=1))
    return feat[key + ["baseline_exclude"] + CHANNELS + [f"{n}_direction" for n in PAIRS]]


def episode_count(dates, alerts) -> int:
    ids = np.flatnonzero(np.asarray(alerts) == 1)
    if not len(ids):
        return 0
    days = np.asarray(dates, dtype="datetime64[D]").astype("int64")[ids]
    return int(1 + np.sum(np.diff(days) > 7))


def choose_threshold(cal: pd.DataFrame, score: str) -> float:
    """Lowest quantile meeting both the alert-day cap and the episode budget on past normal days."""
    cal = cal.dropna(subset=[score]).sort_values("date")
    if len(cal) < 60:
        return float(cal[score].quantile(0.98)) if len(cal) else 0.5
    v, months = cal[score].to_numpy(float), max(cal["date"].dt.to_period("M").nunique(), 1)
    for q in np.linspace(0.80, 0.999, 120):
        th = float(np.quantile(v, q))
        a = (v >= th).astype(int)
        if a.mean() <= DAY_CAP and episode_count(cal["date"].to_numpy(), a) / months <= EPISODE_BUDGET:
            return th
    return float(np.quantile(v, 0.999))


def causal_thresholds(scores: pd.DataFrame, refresh_days: int = 7) -> pd.DataFrame:
    """Per-port thresholds from past normal days only, recalibrated weekly (notebook cell 23)."""
    parts = []
    for _, g in scores.groupby("portname"):
        g = g.sort_values("date").reset_index(drop=True)
        normal = g[g["baseline_exclude"] == 0]
        for ch in CHANNELS:
            g[f"{ch}_threshold"] = np.nan
        for i in range(0, len(g), refresh_days):
            d = g.loc[i, "date"]
            past = normal[normal["date"] < d]
            hist = past[past["date"] >= d - pd.Timedelta(days=CAL_DAYS)]
            if len(hist) < 60:
                hist = past.tail(365)
            if len(hist) < 60:
                continue
            for ch in CHANNELS:
                g.loc[i, f"{ch}_threshold"] = choose_threshold(hist, ch)
        for ch in CHANNELS:
            g[f"{ch}_threshold"] = g[f"{ch}_threshold"].ffill()
            g[f"{ch}_alert"] = (g[ch] >= g[f"{ch}_threshold"]).astype(int)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
