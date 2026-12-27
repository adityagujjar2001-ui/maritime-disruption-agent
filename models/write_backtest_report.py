"""Writes reports/BACKTEST.md from the saved results. Nothing in it is typed by hand.

Usage: python -m models.write_backtest_report
"""
from __future__ import annotations

import json

import pandas as pd

from config.settings import ARTIFACTS, REPORTS

LABEL = {"production": "Production", "xgb_direct_anchored": "XGBoost alone", "sarimax": "SARIMAX", "ma28": "28-day mean", "ma7": "7-day mean",
         "seasonal_ma4": "Same weekday, 4-week mean", "seasonal_naive": "Same weekday last week (lag 7)"}


def md(df: pd.DataFrame, digits: int = 2) -> str:
    f = lambda v: f"{round(v, digits) + 0.0:.{digits}f}" if isinstance(v, float) else str(v)                    # noqa: E731
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False))


def main() -> None:
    choice = json.loads((ARTIFACTS / "model_choice.json").read_text())
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    sig = json.loads((REPORTS / "holdout_significance.json").read_text())
    risk = json.loads((REPORTS / "risk_backtest_summary.json").read_text())
    cols = ["MAE", "RMSE", "WAPE", "R2", "bias"]
    overall = pd.read_csv(REPORTS / "holdout_overall_h1_7.csv")
    overall["model"] = overall["model"].map(LABEL)
    by_h = pd.read_csv(REPORTS / "holdout_by_horizon.csv")
    prod, naive = by_h[by_h.model == "production"], by_h[by_h.model == "seasonal_naive"]
    h = prod[["horizon"] + cols].copy()
    h["lag-7 WAPE"] = naive["WAPE"].to_numpy()
    p = pd.read_csv(REPORTS / "holdout_by_port_h1_7.csv")
    ports = p[p.model == "production"][["portname"] + cols].copy()
    ports["lag-7 WAPE"] = p[p.model == "seasonal_naive"]["WAPE"].to_numpy()
    cov = meta["metrics"]["n_container"]["band_coverage_by_port_h1_7"]
    ports["80% band holds"] = [f"{100 * cov[x]:.0f}%" for x in ports["portname"]]
    cell = pd.read_csv(REPORTS / "holdout_by_port_horizon.csv")
    cell = cell[(cell.model == "production") & (cell.horizon <= 7)].pivot(index="portname", columns="horizon", values="WAPE")
    cell.columns = [f"D+{c}" for c in cell.columns]
    flat = int((ports["R2"] < 0.10).sum())
    sup = [{"Target": t, "Production WAPE": next(r["WAPE"] for r in m["overall_h1_7"] if r["model"] == "production"),
            "lag-7 WAPE": next(r["WAPE"] for r in m["overall_h1_7"] if r["model"] == "seasonal_naive")} for t, m in meta["metrics"].items()]
    rk = pd.DataFrame([{"Signal": k, "Warned before onset": f"{v['warned_before_onset_data_time']}/{v['events']}",
                        "Same, once published": f"{v['warned_before_onset_visible']}/{v['events']}",
                        "Flagged within 7 days after": f"{v['flagged_within_7_days_after_onset']}/{v['events']}",
                        "False-alert days": f"{100 * v['false_alert_day_rate']:.1f}%",
                        "Normal weeks alerting": f"{100 * v['chance_a_normal_week_has_an_alert']:.0f}%"} for k, v in risk.items()])
    variants = pd.DataFrame(choice["variant_wape_1_7"].items(), columns=["XGBoost variant", "WAPE"])
    intervals = pd.DataFrame([{"Comparison": k.replace("production", "Production").replace("_", " "), "Difference (points)": v[0],
                               "95% interval": f"{v[1]:+.2f} to {v[2]:+.2f}"} for k, v in sig.items()])
    champs = {p for p, b in choice["champions"].items() if set(b.values()) != {choice["default"]}}
    text = f"""# Backtest report: daily container-vessel count

Daily forecast origins. Models are refitted each quarter on rows whose target day precedes the quarter, so no origin
sees anything after itself. Variants and fallbacks were chosen on {choice['selection_window'][0]} to {choice['selection_window'][1]}.
The holdout below ({meta['metrics']['n_container']['holdout']}) was scored once, after that choice was frozen.

## Holdout, D+1 to D+7, all eight chokepoints

{md(overall[['model', 'n'] + cols])}

WAPE is in percent; MAE, RMSE and bias are in vessels a day.

Differences in WAPE with 95% block-bootstrap intervals (28-day blocks). An interval that includes zero is a tie.

{md(intervals)}

## By horizon (production)

D+8 to D+16 exist because PortWatch data is 2 to 8 days old when it is read.

{md(h)}

## By chokepoint, D+1 to D+7 (production)

{md(ports)}

**Read R² here, not in the pooled table.** Pooled R² is {overall.loc[overall.model == 'Production', 'R2'].iloc[0]:.2f} only because some chokepoints are always
busier than others. Inside {flat} of the 8 chokepoints it is below 0.10: daily counts scatter around a slowly moving level, and no
model tested here predicts which day will be high or low. The forecast is a good estimate of the level and its band.

Production is the mean of XGBoost and SARIMAX, except for {', '.join(sorted(champs))}, where the 28-day mean was better on the selection window.

## WAPE by chokepoint and horizon (production)

{md(cell.reset_index(), 1)}

## Choosing the XGBoost variant (selection window, D+1 to D+7)

{md(variants)}

## Other targets, same frozen setup

{md(pd.DataFrame(sup))}

## Do traffic signals warn before a disruption?

Ten catalogued events. "Once published" counts an alert only after PortWatch had released that day's data.

{md(rk)}

Ten events are too few to tell these detection rates from luck. Only traffic could be tested: no archive exists of
past weather forecasts, headlines, GDACS alerts or notices, so the external factors are not calibrated.
"""
    (REPORTS / "BACKTEST.md").write_text(text, encoding="utf-8")
    print("wrote", REPORTS / "BACKTEST.md")


if __name__ == "__main__":
    main()
