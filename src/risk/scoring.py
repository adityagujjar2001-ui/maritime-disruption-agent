"""Deterministic 0-100 disruption-risk index. Same inputs, same score. Not a probability."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config.settings import load_yaml

FACTORS = ("traffic", "operations", "security", "disaster", "weather", "economic")


@dataclass
class FactorResult:
    factor: str
    status: str                                   # ok | stale | unavailable | context_only
    daily: list[float] | None = None              # one subscore per forecast day, 0-100; None when unavailable
    drivers: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "stale") and self.daily is not None


def config() -> dict[str, Any]:
    return load_yaml("risk_weights.yaml")


def ramp(value: float | None, points: list[list[float]]) -> float | None:
    """Piecewise-linear map. Points may run upwards (waves) or downwards (visibility)."""
    if value is None or not np.isfinite(value):
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    if xs[0] > xs[-1]:
        xs, ys = xs[::-1], ys[::-1]
    return float(np.interp(value, xs, ys))


# ---------------------------------------------------------------- traffic
def traffic_subscore(shortfall_forecast, shortfall_recent, persistence, corroboration, lo, cfg: dict | None = None):
    """Works on scalars (live) and on Series (backtest), so both use the same arithmetic."""
    c = cfg or config()["traffic"]
    w = c["weights"]
    def grade(x):
        return np.clip((np.asarray(x, float) - lo) / c["span"], 0, 1)
    return 100 * (w["forecast_shortfall"] * grade(shortfall_forecast) + w["recent_shortfall"] * grade(shortfall_recent)
                  + w["persistence"] * np.clip(persistence, 0, 1) + w["fleet_corroboration"] * np.clip(corroboration, 0, 1))


def score_traffic(forecast: dict, signals: dict) -> FactorResult:
    """`signals`: recent_shortfall, persistence, corroboration, lo (see src/risk/traffic_signals.py)."""
    daily = []
    week = 1 - forecast["week_mean_predicted"] / max(forecast["week_mean_normal"], 1e-9)
    for d in forecast["days"]:
        day = 1 - d["predicted"] / max(d["normal"], 1e-9)
        # Half the day itself, half the week: single-day counts are noisy.
        daily.append(round(float(traffic_subscore((day + week) / 2, signals["recent_shortfall"], signals["persistence"],
                                                  signals["corroboration"], signals["lo"])), 1))
    drivers = [
        {"label": "Forecast vs normal", "value": f"{-100 * week:+.0f}%"},
        {"label": "Last 7 observed days vs normal", "value": f"{-100 * signals['recent_shortfall']:+.0f}%"},
        {"label": "Days below the normal range, last 14", "value": f"{100 * signals['persistence']:.0f}%"},
        {"label": "Other fleets also down", "value": f"{100 * signals['corroboration']:.0f}%"},
    ]
    stale = forecast["window_mode"] != "live"
    return FactorResult("traffic", "stale" if stale else "ok", daily, drivers,
                        f"Traffic data ends {forecast['last_observation']}." if stale else "")


# ---------------------------------------------------------------- weather
def score_weather(days: list[dict] | None, profile: str, status: str = "ok", note: str = "") -> FactorResult:
    if not days:
        return FactorResult("weather", "unavailable", None, [], note or "No marine or weather forecast was retrieved.")
    c, daily, drivers = config()["weather"], [], []
    for d in days:
        best = (0.0, None, None)
        seen = False
        for var, curves in c.items():
            if profile not in curves:
                continue
            s = ramp(d.get(var), curves[profile])
            if s is None:
                continue
            seen = True
            if s > best[0]:
                best = (s, var, d[var])
        daily.append(round(best[0], 1) if seen else None)
        if best[1]:
            drivers.append({"label": best[1], "date": d["date"], "value": d[best[1]], "subscore": round(best[0], 1),
                            "evidence_id": d.get("evidence_id")})
    if all(v is None for v in daily):
        return FactorResult("weather", "unavailable", None, [], "The weather response held no usable values.")
    known = [v for v in daily if v is not None]
    gaps = len(daily) - len(known)
    daily = [v if v is not None else max(known) for v in daily]
    drivers.sort(key=lambda x: -x["subscore"])
    return FactorResult("weather", status, daily, drivers[:5],
                        (note + (f" {gaps} day(s) had no forecast; the week's highest known value was used." if gaps else "")).strip())


# ---------------------------------------------------------------- dated evidence (disaster, security, operations)
def combine_impacts(impacts: list[float]) -> float:
    """Noisy-OR over 0-100 impacts: more evidence raises the score, never past 100."""
    return 100 * (1 - math.prod(1 - min(max(i, 0), 100) / 100 for i in impacts))


def score_dated(factor: str, items: list[dict], dates: list[str], status: str, note: str = "",
                base: float = 0.0, base_drivers: list[dict] | None = None) -> FactorResult:
    """`items` carry impact (0-100), event_start, event_end. `base` is a level applied to every day (news)."""
    if status == "unavailable":
        return FactorResult(factor, "unavailable", None, [], note)
    daily = []
    for day in dates:
        active = [i["impact"] for i in items
                  if (i.get("event_start") or "0000")[:10] <= day <= (i.get("event_end") or "9999")[:10]]
        daily.append(round(combine_impacts(active + [base]), 1))
    drivers = sorted(({"label": i["title"], "subscore": round(i["impact"], 1), "evidence_id": i.get("evidence_id")}
                      for i in items), key=lambda x: -x["subscore"])
    return FactorResult(factor, status, daily, (drivers + (base_drivers or []))[:6], note)


# ---------------------------------------------------------------- index
def band_for(index: float) -> str:
    name = "Low"
    for b in config()["bands"]:
        if index >= b["from"]:
            name = b["name"]
    return name


def combine(factors: dict[str, FactorResult], dates: list[str]) -> dict[str, Any]:
    c = config()
    caps, cw = c["caps"], c["completeness_weights"]
    n = len(dates)
    usable = {k: f for k, f in factors.items() if f.usable and caps.get(k, 0) > 0}
    logs = np.zeros((len(usable), n))
    for i, (k, f) in enumerate(usable.items()):
        if len(f.daily) != n:
            raise ValueError(f"{k}: {len(f.daily)} daily values for {n} dates")
        logs[i] = [-math.log(1 - caps[k] * v / 100) for v in f.daily]
    total = logs.sum(axis=0)
    daily = 100 * (1 - np.exp(-total))
    share = np.divide(logs, total, out=np.zeros_like(logs), where=total > 0) * daily   # contributions sum to the index
    completeness = sum(w * (1.0 if factors[k].status == "ok" else 0.5)
                       for k, w in cw.items() if k in factors and factors[k].usable)
    peak = int(np.argmax(daily)) if n else 0
    index = round(float(daily[peak]), 1) if usable else None
    band = band_for(index) if index is not None else "Insufficient data"
    evidence = "full"
    if completeness < c["completeness"]["limited_below"]:
        evidence = "limited"
    if completeness < c["completeness"]["insufficient_below"]:
        evidence = "insufficient"
        # High on partial evidence is still worth showing. Low on partial evidence is not reassurance.
        if band in ("Low", "Moderate"):
            band = "Insufficient data"
    return {
        "index": index, "peak_date": dates[peak] if usable else None,
        "seven_day_average": round(float(daily.mean()), 1) if usable else None,
        "band": band, "is_probability": False, "calibration_status": c["calibration_status"],
        "daily": [{"date": d, "index": round(float(v), 1)} for d, v in zip(dates, daily)] if usable else [],
        "completeness": round(float(completeness), 2), "evidence_level": evidence,
        "missing_factors": [k for k in cw if not factors.get(k) or not factors[k].usable],
        "stale_factors": [k for k in cw if factors.get(k) and factors[k].status == "stale"],
        "factors": {k: asdict(f) | {"cap": caps.get(k, 0),
                                    "peak_subscore": max(f.daily) if f.usable else None,
                                    "contribution": round(float(share[list(usable).index(k)][peak]), 1) if k in usable else None}
                    for k, f in factors.items()},
    }
