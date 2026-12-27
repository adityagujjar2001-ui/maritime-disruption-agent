"""Fit the production forecaster on all available traffic and save it with its evidence.

Usage: python -m models.train_traffic_model
Needs models/artifacts/model_choice.json (written by `evaluate_forecasts select`).
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

import pandas as pd

from config.settings import ARTIFACTS, MAX_HORIZON, PRIMARY_TARGET, REPORTS, SUPPORT_TARGETS, chokepoint_names
from models.evaluate_forecasts import VARIANTS, add_blend, apply_champions, rolling_predictions
from src.data_sources.traffic_store import load_traffic
from src.features.traffic_features import to_wide
from src.forecasting.direct_horizon import DirectForecaster, make_frames
from src.forecasting.intervals import quantile_table, rolling_coverage, scaled_residuals
from src.forecasting.metrics import metric_table


def sarimax_params(series: pd.Series) -> list[float]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(series.tail(3 * 365).to_numpy(), order=(0, 1, 1), seasonal_order=(0, 1, 1, 7)).fit(disp=0, maxiter=60)
    return [float(v) for v in fit.params]


def main() -> None:
    choice = json.loads((ARTIFACTS / "model_choice.json").read_text())
    spec, ports = VARIANTS[choice["xgb_variant"]], chokepoint_names()
    traffic, data_meta = load_traffic()
    horizons = list(range(1, MAX_HORIZON + 1))
    metrics: dict[str, dict] = {}
    now = datetime.now(timezone.utc)

    for target in (PRIMARY_TARGET, *SUPPORT_TARGETS):
        wide = to_wide(traffic, target)[ports]
        cutoff = wide.index.max()
        # Out-of-sample record for the last ~18 months: feeds the bands and the reported metrics.
        path = REPORTS / f"oos_{target}.parquet"
        if path.exists() and pd.read_parquet(path, columns=["origin"])["origin"].max() >= cutoff - pd.Timedelta(days=1):
            oos = pd.read_parquet(path)
        else:
            oos = rolling_predictions(wide, "2024-01-01", cutoff - pd.Timedelta(days=1), {choice["xgb_variant"]: spec})
            oos = add_blend(oos, choice["xgb_variant"])
            oos["production"] = apply_champions(oos, choice)
            oos.to_parquet(path, index=False)
        hold = oos[(oos["origin"] >= "2025-01-01") & (oos["horizon"] <= 7)]
        cov = rolling_coverage(oos, "production", "2025-01-01")
        models = ["production", choice["xgb_variant"], "sarimax", "seasonal_naive", "ma28"]
        metrics[target] = {
            "holdout": "2025-01-01 to " + str(cutoff.date()),
            "overall_h1_7": metric_table(hold, [], models).round(3).to_dict("records"),
            "by_port_h1_7": metric_table(hold, ["portname"], ["production", "seasonal_naive"]).round(3).to_dict("records"),
            "by_horizon": metric_table(oos[oos["origin"] >= "2025-01-01"], ["horizon"], ["production", "seasonal_naive"]).round(3).to_dict("records"),
            "band_nominal": 0.80,
            "band_coverage_by_port_h1_7": cov[cov["horizon"] <= 7].groupby("portname")["covered"].mean().round(3).to_dict(),
            "band_coverage_overall_h1_7": round(float(cov.loc[cov["horizon"] <= 7, "covered"].mean()), 3),
        }
        frames = make_frames(wide, horizons, ports)
        fc = DirectForecaster(spec, ports, horizons).fit(frames, cutoff)
        folder = ARTIFACTS / target
        folder.mkdir(parents=True, exist_ok=True)
        for (_, h), model in fc.models.items():
            model.save_model(folder / f"h{h:02d}.ubj")
        bundle = {"features": fc.features, "sarimax_params": {p: sarimax_params(wide[p]) for p in ports},
                  "bands": quantile_table(scaled_residuals(oos, "production"), cutoff).to_dict("records")}
        (folder / "bundle.json").write_text(json.dumps(bundle))
        print(target, "trained to", cutoff.date(), "| coverage", metrics[target]["band_coverage_overall_h1_7"], flush=True)

    meta = {"model_version": f"{choice['default']}-{now:%Y%m%d}", "trained_at": now.isoformat(timespec="seconds"),
            "training_cutoff": data_meta["latest_observation"], "data": data_meta, "choice": choice, "metrics": metrics,
            "horizons": horizons, "python": platform.python_version(),
            "packages": {p: version(p) for p in ("xgboost", "pandas", "numpy", "statsmodels", "scikit-learn")}}
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
