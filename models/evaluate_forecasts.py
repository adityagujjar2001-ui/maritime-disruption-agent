"""Rolling-origin evaluation of the seven-day (and publication-lag) forecast.

Protocol
  * Daily origins. Models refit at the start of each calendar quarter, using only rows whose target day is
    before the quarter starts, so every origin is forecast by a model that never saw anything after it.
  * Selection window 2022-01-01..2024-12-31: model variants and fallbacks are chosen here.
  * Holdout 2025-01-01..end of data: scored once, with the choice already frozen.

Usage
  python -m models.evaluate_forecasts select     # compare variants on the selection window
  python -m models.evaluate_forecasts holdout    # score the frozen choice on the holdout
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from config.settings import ARTIFACTS, MAX_HORIZON, PRIMARY_TARGET, REPORTS, chokepoint_names
from src.data_sources.traffic_store import load_static
from src.features.traffic_features import to_wide
from src.forecasting.baselines import sarimax_paths, simple_baselines
from src.forecasting.direct_horizon import DirectForecaster, ModelSpec, make_frames
from src.forecasting.metrics import metric_table

HORIZONS = range(1, MAX_HORIZON + 1)
SELECT = ("2022-01-01", "2024-12-31")
HOLDOUT_START = "2025-01-01"
VARIANTS = {
    "xgb_direct_raw": ModelSpec("xgb_direct_raw", extended=False, anchored=False),
    "xgb_direct_ext": ModelSpec("xgb_direct_ext", extended=True, anchored=False),
    "xgb_direct_anchored": ModelSpec("xgb_direct_anchored", extended=True, anchored=True),
    "xgb_pooled_horizon": ModelSpec("xgb_pooled_horizon", extended=True, anchored=True, pooled_horizon=True),
    "xgb_per_port": ModelSpec("xgb_per_port", extended=True, anchored=True, per_port=True),
}
BASELINES = ["seasonal_naive", "seasonal_ma4", "ma7", "ma28", "sarimax"]


def quarter_blocks(start: str, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    starts = pd.date_range(start, end, freq="QS")
    return [(s, min(s + pd.offsets.QuarterEnd(0), end)) for s in starts]


def rolling_predictions(wide: pd.DataFrame, start: str, end: str | pd.Timestamp, variants: dict[str, ModelSpec],
                        with_baselines: bool = True, horizons: range = HORIZONS) -> pd.DataFrame:
    """Long table of forecasts: origin, portname, horizon, target_date, y, and one column per model."""
    ports = list(wide.columns)
    end = pd.Timestamp(end)
    frames = make_frames(wide, horizons, ports)
    simple = simple_baselines(wide, horizons) if with_baselines else {}
    parts = []
    for block_start, block_end in quarter_blocks(start, end):
        t0, cutoff = time.time(), block_start - pd.Timedelta(days=1)
        fitted = {n: DirectForecaster(s, ports, list(horizons)).fit(frames, cutoff) for n, s in variants.items()}
        sar = {}
        if with_baselines:
            history = wide.loc[max(wide.index[0], cutoff - pd.Timedelta(days=3 * 365)):block_end]
            for p in ports:
                path = sarimax_paths(history.loc[:cutoff, p], history[p], horizons)
                sar[p] = pd.DataFrame(path, index=history.index, columns=list(horizons))
        for h in horizons:
            f = frames[h]
            rows = f[f["origin"].between(block_start, block_end)]
            out = rows[["origin", "portname", "horizon", "target_date", "y", "ma28"]].copy()
            for n, m in fitted.items():
                out[n] = m.predict(rows, h)
            for n, by_h in simple.items():
                out[n] = by_h[h].stack().reindex(pd.MultiIndex.from_frame(rows[["origin", "portname"]])).to_numpy()
            if with_baselines:
                lookup = pd.concat({p: sar[p][h] for p in ports})
                out["sarimax"] = lookup.reindex(pd.MultiIndex.from_frame(rows[["portname", "origin"]])).to_numpy()
            parts.append(out)
        print(f"  {block_start.date()}..{block_end.date()}  {time.time() - t0:.0f}s", flush=True)
    return pd.concat(parts, ignore_index=True)


def load_wide(target: str = PRIMARY_TARGET) -> pd.DataFrame:
    return to_wide(load_static()[0], target)[chokepoint_names()]


def block_bootstrap_diff(preds: pd.DataFrame, a: str, b: str, n: int = 2000, block_days: int = 28) -> tuple[float, float, float]:
    """WAPE(a) - WAPE(b) in points with a 95% interval, resampling 28-day blocks of origins together."""
    block = (preds["origin"] - preds["origin"].min()).dt.days // block_days
    diff = ((preds[a] - preds["y"]).abs() - (preds[b] - preds["y"]).abs()).groupby(block).sum().to_numpy()
    denom = preds["y"].groupby(block).sum().to_numpy()
    idx = np.random.default_rng(0).integers(0, len(denom), (n, len(denom)))
    boot = 100 * diff[idx].sum(axis=1) / denom[idx].sum(axis=1)
    return float(100 * diff.sum() / denom.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def add_blend(preds: pd.DataFrame, xgb: str) -> pd.DataFrame:
    return preds.assign(blend=(preds[xgb] + preds["sarimax"]) / 2)


def choose(preds: pd.DataFrame) -> dict:
    """Promotion rule, applied to the selection window only.

    1. Best XGBoost variant by pooled D+1..D+7 WAPE.
    2. Default production model = equal-weight mean of that variant and SARIMAX, if the bootstrap says the
       blend beats the variant alone; otherwise the variant alone.
    3. For each chokepoint and horizon band, a simpler comparator takes over only if it is more than 1% better
       (relative) and the 95% bootstrap interval of the difference excludes zero.
    """
    pooled = metric_table(preds[preds["horizon"] <= 7], [], list(VARIANTS)).set_index("model")["WAPE"]
    xgb = pooled.idxmin()
    preds = add_blend(preds, xgb)
    week = preds[preds["horizon"] <= 7]
    tests = {f"{xgb} minus {m}": [round(v, 3) for v in block_bootstrap_diff(week, xgb, m)]
             for m in ["blend"] + BASELINES}
    default = "blend" if tests[f"{xgb} minus blend"][1] > 0 else xgb
    champions: dict[str, dict[str, str]] = {}
    for p, gp in preds.groupby("portname"):
        for band, lo, hi in (("1-7", 1, 7), ("8-16", 8, MAX_HORIZON)):
            g = gp[gp["horizon"].between(lo, hi)]
            w = metric_table(g, [], [default] + BASELINES).set_index("model")["WAPE"]
            best, pick = w.idxmin(), default
            if best != default and w[best] < 0.99 * w[default] and block_bootstrap_diff(g, default, best)[1] > 0:
                pick = best
            champions.setdefault(p, {})[band] = pick
    return {"xgb_variant": xgb, "default": default, "selection_window": list(SELECT),
            "variant_wape_1_7": pooled.round(3).to_dict(),
            "wape_difference_pp_with_95pct_interval": tests, "champions": champions}


def apply_champions(preds: pd.DataFrame, choice: dict) -> pd.Series:
    out = pd.Series(np.nan, index=preds.index)
    for p, bands in choice["champions"].items():
        for b, model in bands.items():
            lo, hi = map(int, b.split("-"))
            m = (preds["portname"] == p) & preds["horizon"].between(lo, hi)
            out[m] = preds.loc[m, model]
    return out


def main(stage: str) -> None:
    REPORTS.mkdir(exist_ok=True)
    wide = load_wide()
    if stage == "select":
        cached = REPORTS / "preds_select.parquet"
        preds = pd.read_parquet(cached) if cached.exists() else rolling_predictions(wide, *SELECT, VARIANTS)
        preds.to_parquet(cached, index=False)
        choice = choose(preds)
        (ARTIFACTS / "model_choice.json").write_text(json.dumps(choice, indent=2))
        preds = add_blend(preds, choice["xgb_variant"])
        models = ["blend"] + list(VARIANTS) + BASELINES
        print(json.dumps(choice, indent=2))
        by_h = metric_table(preds, ["horizon"], models)
        by_h.to_csv(REPORTS / "select_by_horizon.csv", index=False)
        metric_table(preds[preds.horizon <= 7], ["portname"], models).to_csv(REPORTS / "select_by_port_h1_7.csv", index=False)
        print(by_h.pivot(index="horizon", columns="model", values="WAPE").round(2).to_string())
        print(metric_table(preds[preds.horizon <= 7], ["portname"], models)
              .pivot(index="portname", columns="model", values="WAPE").round(2).to_string())
    elif stage == "holdout":
        choice = json.loads((ARTIFACTS / "model_choice.json").read_text())
        xgb = choice["xgb_variant"]
        preds = rolling_predictions(wide, HOLDOUT_START, wide.index.max() - pd.Timedelta(days=1), {xgb: VARIANTS[xgb]})
        preds = add_blend(preds, xgb)
        preds["production"] = apply_champions(preds, choice)
        preds.to_parquet(REPORTS / "preds_holdout.parquet", index=False)
        models = ["production", xgb] + BASELINES
        choice["holdout_difference_pp_with_95pct_interval"] = {
            f"production minus {m}": [round(v, 3) for v in block_bootstrap_diff(preds[preds.horizon <= 7], "production", m)]
            for m in [xgb] + BASELINES}
        (REPORTS / "holdout_significance.json").write_text(
            json.dumps(choice["holdout_difference_pp_with_95pct_interval"], indent=2))
        for name, by, mask in [("by_horizon", ["horizon"], slice(None)),
                               ("by_port_h1_7", ["portname"], preds.horizon <= 7),
                               ("by_port_horizon", ["portname", "horizon"], slice(None)),
                               ("overall_h1_7", [], preds.horizon <= 7)]:
            t = metric_table(preds.loc[mask], by, models)
            t.to_csv(REPORTS / f"holdout_{name}.csv", index=False)
            if len(by) < 2:
                print(name)
                print((t.pivot(index=by[0], columns="model", values="WAPE") if by else t).round(2).to_string())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
