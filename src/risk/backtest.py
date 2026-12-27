"""Backtest of the traffic part of the index against the recovered event catalogue.

Only traffic can be tested historically. No archive exists of the weather forecasts, headlines, GDACS alerts or
notices as they stood on past days, so the external factors stay uncalibrated and this module says so.

Two clocks are reported:
  data time     the alert is dated by the traffic day that triggered it (how the notebook counts lead time)
  visible time  the alert counts only once PortWatch had published that day. PortWatch publishes on Tuesdays with
                data up to the previous Sunday, so a traffic day becomes visible 2 to 8 days later.

Usage: python -m src.risk.backtest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config.settings import PRIMARY_TARGET, REPORTS, chokepoint_names
from models.evaluate_forecasts import VARIANTS, add_blend, apply_champions, rolling_predictions
from src.data_sources.events import load_events
from src.data_sources.traffic_store import load_static
from src.features.normal import normal_level
from src.features.traffic_features import to_wide
from src.forecasting.anomaly import causal_thresholds, channel_scores, choose_threshold, episode_count, mark_baseline_exclusions
from src.risk.scoring import config, traffic_subscore
from src.risk.traffic_signals import signal_panel

START = "2020-07-01"


def last_visible_day(day: pd.Timestamp) -> pd.Timestamp:
    """Newest traffic day published by `day`: the Sunday before the most recent Tuesday."""
    tuesday = day - pd.Timedelta(days=(day.dayofweek - 1) % 7)
    return tuesday - pd.Timedelta(days=2)


def out_of_sample_forecasts(wide: pd.DataFrame, choice: dict) -> pd.DataFrame:
    """Production forecasts for every origin since START, each from models fitted before its quarter."""
    path = REPORTS / "oos_backtest_h1_7.parquet"
    if path.exists():
        return pd.read_parquet(path)
    needed = [REPORTS / "preds_select.parquet", REPORTS / "preds_holdout.parquet"]
    if not all(p.exists() for p in needed):
        raise SystemExit("Run `python -m models.evaluate_forecasts select` and `... holdout` first (about 10 minutes).")
    xgb = choice["xgb_variant"]
    early = rolling_predictions(wide, START, "2021-12-31", {xgb: VARIANTS[xgb]}, horizons=range(1, 8))
    keep = ["origin", "portname", "horizon", "y", "ma28", xgb, "sarimax", "seasonal_naive"]
    parts = [early[keep], pd.read_parquet(REPORTS / "preds_select.parquet")[keep],
             pd.read_parquet(REPORTS / "preds_holdout.parquet")[keep]]
    p = pd.concat(parts, ignore_index=True)
    p = add_blend(p[p["horizon"] <= 7], xgb)
    p["production"] = apply_champions(p, choice)
    p.to_parquet(path, index=False)
    return p


def traffic_index_history(traffic: pd.DataFrame, events: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    ports = chokepoint_names()
    sub = traffic[traffic["portname"].isin(ports)]
    exclude = sub.assign(e=mark_baseline_exclusions(sub, events)).pivot(index="date", columns="portname", values="e")
    panel = signal_panel(traffic, ports, exclude)
    week = forecasts.groupby(["origin", "portname"])["production"].mean().unstack().reindex(panel["container"].index)[ports]
    normal = normal_level(panel["container"])
    score = traffic_subscore(1 - week / normal, panel["recent_shortfall"], panel["persistence"], panel["corroboration"], panel["lo"])
    score = pd.DataFrame(score, index=week.index, columns=ports).where(week.notna())
    out = (config()["caps"]["traffic"] * score).stack().rename("index_traffic").reset_index()
    out.columns = ["date", "portname", "index_traffic"]
    out = out.dropna(subset=["index_traffic"])          # days without a score are not alert-free days
    return out.merge(exclude.stack().rename("baseline_exclude").reset_index().rename(columns={"level_0": "date"}), on=["date", "portname"])


def add_causal_alert(hist: pd.DataFrame, col: str) -> pd.DataFrame:
    parts = []
    for _, g in hist.groupby("portname"):
        g = g.sort_values("date").reset_index(drop=True)
        th = pd.Series(np.nan, index=g.index)
        for i in range(0, len(g), 7):
            past = g[(g["date"] < g.loc[i, "date"]) & (g["baseline_exclude"] == 0)]
            recent = past[past["date"] >= g.loc[i, "date"] - pd.Timedelta(days=365)]
            use = recent if len(recent) >= 60 else past.tail(365)
            if len(use) >= 60:
                # Never alert below the bottom of the Moderate band: a tiny score can be a high quantile in calm seas.
                th[i] = max(choose_threshold(use, col), 10.0 if col == "index_traffic" else 0.0)
        g["threshold"] = th.ffill()
        g["alert"] = ((g[col] >= g["threshold"]) & g["threshold"].notna()).astype(int)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def evaluate_alerts(h: pd.DataFrame, alert: str, events: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    s = h.set_index(["portname", "date"])[alert]
    rows = []
    for e in events.itertuples():
        on = e.onset_date
        pre = [on - pd.Timedelta(days=k) for k in range(7, 0, -1)]
        post = [on + pd.Timedelta(days=k) for k in range(0, 8)]
        get = lambda d: int(s.get((e.portname, d), 0))                                     # noqa: E731
        data_lead = next((k for k, d in zip(range(7, 0, -1), pre) if get(d)), None)
        # Visible lead: first pre-onset calendar day on which a published alert from the last 7 traffic days existed.
        def seen(day, first=on - pd.Timedelta(days=7)):
            newest = last_visible_day(day)
            return any(get(newest - pd.Timedelta(days=k)) for k in range(0, 7) if newest - pd.Timedelta(days=k) >= first)
        vis_lead = next((k for k, d in zip(range(7, 0, -1), pre) if seen(d)), None)
        delay = next((k for k, d in enumerate(post) if get(d)), None)
        rows.append({"event_group": e.event_group, "portname": e.portname, "onset": on.date(), "class": e.predictability_class,
                     "lead_days_data_time": data_lead, "lead_days_visible": vis_lead, "days_after_onset_first_alert": delay})
    ev = pd.DataFrame(rows)
    pre_window = pd.Series(False, index=h.index)
    for e in events.itertuples():
        pre_window |= h["portname"].eq(e.portname) & h["date"].between(e.onset_date - pd.Timedelta(days=7), e.onset_date)
    normal = h[(h["baseline_exclude"] == 0) & ~pre_window]
    eps = sum(episode_count(g.sort_values("date")["date"].to_numpy(), g.sort_values("date")[alert].to_numpy())
              for _, g in normal.groupby("portname"))
    months = normal.assign(m=normal["date"].dt.to_period("M")).drop_duplicates(["portname", "m"]).shape[0]
    # How often a random ordinary week contains an alert: the detection rate luck alone would give.
    ordinary = normal.sort_values(["portname", "date"])
    hit = ordinary.groupby("portname")[alert].transform(lambda x: x.rolling(7, min_periods=7).max())
    summary = {"events": len(ev), "chance_a_normal_week_has_an_alert": round(float(hit.mean()), 3), "warned_before_onset_data_time": int(ev["lead_days_data_time"].notna().sum()),
               "warned_before_onset_visible": int(ev["lead_days_visible"].notna().sum()),
               "flagged_within_7_days_after_onset": int(ev["days_after_onset_first_alert"].notna().sum()),
               "false_alert_day_rate": round(float(normal[alert].mean()), 4),
               "false_alert_episodes_per_port_month": round(eps / months, 3), "normal_port_days": int(len(normal))}
    return summary, ev


def main() -> None:
    traffic, events = load_static()[0], load_events()
    choice = json.loads((REPORTS.parent / "models" / "artifacts" / "model_choice.json").read_text())
    wide = to_wide(traffic, PRIMARY_TARGET)[chokepoint_names()]
    hist = traffic_index_history(traffic, events, out_of_sample_forecasts(wide, choice))
    hist = add_causal_alert(hist, "index_traffic")
    hist["moderate_plus"] = (hist["index_traffic"] >= 30).astype(int)
    hist["high_plus"] = (hist["index_traffic"] >= 60).astype(int)
    nb = causal_thresholds(channel_scores(traffic, events, chokepoint_names()))
    nb = nb[nb["date"] >= START].rename(columns={"system_score_alert": "notebook_system_warning"})
    results, tables = {}, {}
    for name, frame, col in [("index_causal_threshold", hist, "alert"), ("index_moderate_or_above", hist, "moderate_plus"),
                             ("index_high_or_above", hist, "high_plus"), ("notebook_system_warning", nb, "notebook_system_warning")]:
        results[name], ev = evaluate_alerts(frame, col, events)
        tables[name] = ev
        ev.to_csv(REPORTS / f"risk_backtest_{name}.csv", index=False)
    hist.to_parquet(REPORTS / "traffic_index_history.parquet", index=False)
    nb.to_parquet(REPORTS / "notebook_scores_history.parquet", index=False)
    (REPORTS / "risk_backtest_summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    for n, t in tables.items():
        print("\n", n)
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
