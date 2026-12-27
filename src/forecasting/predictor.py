"""Load the saved models and produce forecasts for a chokepoint. No training happens here."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from config.settings import ARTIFACTS, MAX_HORIZON, PRIMARY_TARGET, REPORT_HORIZON, STALE_AFTER_DAYS, chokepoint_names
from models.evaluate_forecasts import VARIANTS
from src.features.normal import normal_for, structural_reference
from src.features.traffic_features import horizon_frame, origin_features, to_wide
from src.forecasting.direct_horizon import DirectForecaster
from src.forecasting.intervals import band


@lru_cache(maxsize=1)
def metadata() -> dict:
    return json.loads((ARTIFACTS / "metadata.json").read_text())


@lru_cache(maxsize=4)
def _bundle(target: str) -> tuple[DirectForecaster, dict]:
    meta, folder = metadata(), ARTIFACTS / target
    fc = DirectForecaster(VARIANTS[meta["choice"]["xgb_variant"]], chokepoint_names(), list(range(1, MAX_HORIZON + 1)))
    for h in fc.horizons:
        model = XGBRegressor()
        model.load_model(folder / f"h{h:02d}.ubj")
        fc.models[(None, h)] = model
    bundle = json.loads((folder / "bundle.json").read_text())
    if bundle["features"] != fc.features:
        raise RuntimeError("Saved feature list differs from the code. Re-run models.train_traffic_model.")
    return fc, bundle


def _sarimax_forecast(series: pd.Series, params: list[float], horizons: int) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fr = SARIMAX(series.tail(3 * 365).to_numpy(), order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).filter(params).filter_results
    z, t, a = fr.design[:, :, 0], fr.transition[:, :, 0], fr.predicted_state[:, -1]
    out = []
    for _ in range(horizons):
        out.append(float((z @ a)[0]))
        a = t @ a
    return np.clip(out, 0, None)


def forecast_path(wide: pd.DataFrame, portname: str, target: str, origin: pd.Timestamp) -> pd.DataFrame:
    """All 16 horizons from one origin. Rows after `origin` are cut off before any feature is built."""
    hist = wide.loc[:origin]
    fc, bundle = _bundle(target)
    xgb, ma28 = [], float(hist[portname].tail(28).mean())
    recent = hist[[portname]].tail(200)                      # longest feature window is 91 days
    base = origin_features(recent)
    for h in fc.horizons:
        rows = horizon_frame(recent, h, list(wide.columns), only=[portname], base=base)
        row = rows[rows["origin"] == origin]
        xgb.append(float(fc.predict(row, h)[0]))
    df = pd.DataFrame({"horizon": fc.horizons, "xgb": xgb,
                       "sarimax": _sarimax_forecast(hist[portname], bundle["sarimax_params"][portname], MAX_HORIZON)})
    df["blend"], df["ma28"] = (df["xgb"] + df["sarimax"]) / 2, ma28
    champs = metadata()["choice"]["champions"][portname]
    df["model_used"] = [champs["1-7" if h <= 7 else "8-16"] for h in df["horizon"]]
    lookup = {"blend": "blend", "ma28": "ma28", "sarimax": "sarimax", metadata()["choice"]["xgb_variant"]: "xgb"}
    df["prediction"] = [r[lookup[r["model_used"]]] for _, r in df.iterrows()]
    q = pd.DataFrame(bundle["bands"]).query("portname == @portname").set_index("horizon").reindex(df["horizon"])
    df["low"], df["high"] = band(df["prediction"].to_numpy(), np.full(len(df), ma28), q["lo"].to_numpy(), q["hi"].to_numpy())
    df["date"] = origin + pd.to_timedelta(df["horizon"], unit="D")
    df["normal"] = normal_for(wide, origin, pd.DatetimeIndex(df["date"]), portname)
    return df


def forecast_7_days(traffic: pd.DataFrame, portname: str, issue_date: pd.Timestamp, target: str = PRIMARY_TARGET,
                    origin: pd.Timestamp | None = None) -> dict:
    """Exactly seven daily predictions.

    `issue_date` is the day the forecast is made; `origin` is the last day of observed traffic. While the gap is
    normal for a weekly feed (9 days or less) the seven days are issue_date+1 .. +7. With an older feed no model
    here can reach the coming week, so the window is the seven days after the last observation and
    `window_mode` is 'historical', which every consumer must show as out of date.
    """
    wide = to_wide(traffic, target)[chokepoint_names()]
    origin = pd.Timestamp(origin) if origin is not None else wide.index.max()
    issue_date = pd.Timestamp(issue_date).normalize()
    lag = (issue_date - origin).days
    if lag < 0:
        raise ValueError("issue_date is before the last observation; pass an earlier origin")
    live = lag <= STALE_AFTER_DAYS
    path = forecast_path(wide, portname, target, origin)
    first = lag + 1 if live else 1
    week = path[path["horizon"].between(first, first + REPORT_HORIZON - 1)].reset_index(drop=True)
    assert len(week) == REPORT_HORIZON
    hist = wide.loc[:origin, portname]
    recent_normal = normal_for(wide, origin, pd.DatetimeIndex(hist.tail(14).index), portname)
    ref = float(structural_reference(wide.loc[:origin, [portname]]).iloc[-1, 0])
    return {
        "portname": portname, "target": target, "issue_date": str(issue_date.date()),
        "last_observation": str(origin.date()), "data_age_days": lag, "window_mode": "live" if live else "historical",
        "model_version": metadata()["model_version"], "training_cutoff": metadata()["training_cutoff"],
        "days": [{"day": i + 1, "date": str(r.date.date()), "horizon_from_last_observation": int(r.horizon),
                  "predicted": round(float(r.prediction), 1), "low80": round(float(r.low), 1), "high80": round(float(r.high), 1),
                  "normal": round(float(r.normal), 1), "model_used": r.model_used}
                 for i, r in enumerate(week.itertuples())],
        "bridge_days": [{"date": str(r.date.date()), "predicted": round(float(r.prediction), 1)}
                        for r in path[path["horizon"] < first].itertuples()],
        "recent_actual": [{"date": str(d.date()), "value": float(v), "normal": round(float(n), 1)}
                          for (d, v), n in zip(hist.tail(14).items(), recent_normal)],
        "history": [{"date": str(d.date()), "value": float(v)} for d, v in hist.tail(120).items()],
        "week_mean_predicted": round(float(week["prediction"].mean()), 2),
        "week_mean_normal": round(float(week["normal"].mean()), 2),
        "deviation_pct": round(100 * float(week["prediction"].mean() / max(week["normal"].mean(), 1e-9) - 1), 1),
        "structural_reference": ref,
        "structural_gap_pct": round(100 * float(week["prediction"].mean() / ref - 1), 1) if ref else None,
    }
