"""Builds the evidence bundle for one chokepoint: forecast, evidence, risk, source health.

Everything numeric is settled here. The report layer and the UI only read the result.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from functools import lru_cache
from typing import Any

import pandas as pd

from config.settings import SUPPORT_TARGETS, chokepoint_names, get_chokepoint
from src.data_sources import acled, gdacs, gdelt, open_meteo, operational_notices, portwatch, world_bank
from src.data_sources.events import load_events
from src.data_sources.http import SourceUnavailable
from src.data_sources.traffic_store import load_traffic
from src.forecasting.anomaly import CHANNELS, channel_scores, choose_threshold, mark_baseline_exclusions
from src.forecasting.predictor import forecast_7_days, metadata
from src.risk.scoring import FactorResult, combine, combine_impacts, score_dated, score_traffic, score_weather
from src.risk.traffic_signals import signal_panel, signals_at
from src.schemas.evidence import Evidence
from src.services.source_health import SourceHealth


def _now() -> datetime:
    return datetime.now(timezone.utc)


@lru_cache(maxsize=2)
def _traffic_context(version: str) -> dict[str, Any]:
    """Signals shared by all chokepoints; recomputed only when the traffic table changes."""
    traffic, meta = load_traffic()
    ports = chokepoint_names()
    sub = traffic[traffic["portname"].isin(ports)]
    excl = sub.assign(e=mark_baseline_exclusions(sub, load_events())).pivot(index="date", columns="portname", values="e")
    return {"traffic": traffic, "meta": meta, "panel": signal_panel(traffic, ports, excl)}


def traffic_context() -> dict[str, Any]:
    _, meta = load_traffic()
    return _traffic_context(f"{meta['source']}|{meta['latest_observation']}|{meta['fetched_at']}")


@lru_cache(maxsize=2)
def _anomaly_watch(version: str) -> dict[str, dict]:
    scores = channel_scores(load_traffic()[0], load_events(), chokepoint_names())
    out = {}
    for port, g in scores.groupby("portname"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        past = g[(g["date"] < last["date"]) & (g["baseline_exclude"] == 0)]
        cal = past[past["date"] >= last["date"] - pd.Timedelta(days=180)]
        cal = cal if len(cal) >= 60 else past.tail(365)
        ch = {}
        for c in CHANNELS:
            name, th = c.removesuffix("_score"), choose_threshold(cal, c)
            ch[name] = {"score": round(float(last[c]), 3), "threshold": round(th, 3), "alert": bool(last[c] >= th),
                        "direction": "below expected" if last[f"{name}_direction"] < 0 else "above expected"}
        fleets = [n for n, v in ch.items() if n != "system" and v["alert"]]
        state = ("Confirmed across channels" if ch["system"]["alert"] and fleets else "System warning" if ch["system"]["alert"]
                 else "Fleet watch" if fleets else "Normal")
        out[port] = {"date": str(last["date"].date()), "state": state, "channels": ch, "alerting_fleets": fleets}
    return out


def anomaly_watch() -> dict[str, dict]:
    """The notebook's warning hierarchy on the newest traffic day. Shown beside the index, not inside it."""
    _, meta = load_traffic()
    return _anomaly_watch(f"{meta['latest_observation']}|{meta['fetched_at']}")


def refresh_traffic() -> SourceHealth:
    checked = _now().isoformat(timespec="seconds")
    try:
        info = portwatch.refresh()
        return SourceHealth("IMF PortWatch", "ok", checked, f"{info['source']}: {info['rows_added']} rows added, {info['rows_revised']} revised",
                            info["fetched_at"], info["rows"])
    except SourceUnavailable as exc:
        meta = load_traffic()[1]
        return SourceHealth("IMF PortWatch", "unavailable", checked,
                            f"Refresh failed, still using data to {meta['latest_observation']}. {exc}", meta["fetched_at"], meta["rows"])


def _fetch_all(jobs: dict[str, Callable[[], Any]]) -> dict[str, Any]:
    """Run the connectors in parallel. A failure is returned as its exception, never as an empty result."""
    def guarded(fn):
        try:
            return fn()
        except Exception as exc:                    # one malformed payload must not take the app down
            return exc
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return dict(zip(jobs, pool.map(guarded, jobs.values())))


def build_bundle(portname: str, *, now: datetime | None = None, fetch_external: bool = True, force: bool = False) -> dict[str, Any]:
    now = now or _now()
    cp, today, ctx = get_chokepoint(portname), now.date(), traffic_context()
    checked = now.isoformat(timespec="seconds")
    issue = pd.Timestamp(today)
    forecast = forecast_7_days(ctx["traffic"], portname, issue)
    support = {t: {k: v for k, v in forecast_7_days(ctx["traffic"], portname, issue, target=t).items()
                   if k in ("week_mean_predicted", "week_mean_normal", "deviation_pct", "days")} for t in SUPPORT_TARGETS}
    # External evidence always describes the coming week from today, whatever the age of the traffic data.
    dates = [str((issue + pd.Timedelta(days=i)).date()) for i in range(1, 8)]
    age, live = forecast["data_age_days"], forecast["window_mode"] == "live"
    health = [SourceHealth("IMF PortWatch", "ok" if live else "stale", checked,
                           f"Latest observation {forecast['last_observation']}, {age} days old", ctx["meta"]["fetched_at"], ctx["meta"]["rows"])]
    evidence: list[Evidence] = []

    traffic_factor = score_traffic(forecast, signals_at(ctx["panel"], portname, pd.Timestamp(forecast["last_observation"])))
    if not live:
        # Months-old traffic says nothing about next week, so it must not feed next week's index.
        traffic_factor = FactorResult("traffic", "unavailable", None, traffic_factor.drivers,
                                      f"Traffic data ends {forecast['last_observation']} ({age} days ago): too old to score the coming week.")
    factors: dict[str, FactorResult] = {"traffic": traffic_factor}

    use_acled = acled.configured()
    jobs = {
        "Open-Meteo": lambda: open_meteo.daily_outlook(cp, force=force),
        "GDACS": lambda: gdacs.alerts(cp, today, force=force),
        "GDELT": lambda: gdelt.headlines(cp, now, force=force),
        "Official notices": lambda: operational_notices.notices(cp, today, force=force),
        "World Bank": lambda: world_bank.context(cp, force=force),
    } | ({"ACLED": lambda: acled.pressure(cp, today, force=force)} if use_acled else {})
    got = _fetch_all(jobs) if fetch_external else {k: SourceUnavailable("") for k in jobs}

    def result(name: str, status_at: int):
        """The connector's tuple, or None; either way its health is recorded."""
        r = got[name]
        if isinstance(r, Exception):
            detail = str(r) if isinstance(r, SourceUnavailable) else f"Unexpected response: {type(r).__name__}"
            health.append(SourceHealth(name, "unavailable" if fetch_external else "not_fetched", checked, detail))
            return None
        records = r[3] if name == "Open-Meteo" else r[0]
        health.append(SourceHealth(name, r[status_at], checked, r[status_at + 1], checked, len(records)))
        return r

    if (wx := result("Open-Meteo", 1)) is not None:
        by_date = {d["date"]: d for d in wx[0]}
        factors["weather"] = score_weather([by_date.get(d, {"date": d}) for d in dates], cp["weather_profile"], wx[1], wx[2])
        subs = {x["evidence_id"]: x["subscore"] for x in factors["weather"].drivers}
        evidence += [e.model_copy(update={"impact": subs.get(e.evidence_id, 0.0)}) for e in wx[3] if e.event_start in dates]
    else:
        factors["weather"] = score_weather(None, cp["weather_profile"])

    if (gd := result("GDACS", 1)) is not None:
        evidence += gd[0]
        factors["disaster"] = score_dated("disaster", [e.model_dump() for e in gd[0]], dates, gd[1], gd[2])
    else:
        factors["disaster"] = score_dated("disaster", [], dates, "unavailable", "GDACS could not be reached.")

    news, notes = result("GDELT", 2), result("Official notices", 1)
    conflict = result("ACLED", 2) if use_acled else None
    if not use_acled:
        health.append(SourceHealth("ACLED", "not_configured", checked, "Optional. Set ACLED_EMAIL and ACLED_PASSWORD."))
    evidence += (news[0] if news else []) + (notes[0] if notes else []) + (conflict[0] if conflict else [])
    for factor in ("security", "operations"):
        sources = [news, notes] + ([conflict] if factor == "security" and use_acled else [])
        if all(x is None for x in sources):
            factors[factor] = score_dated(factor, [], dates, "unavailable", "No source for this factor could be reached.")
            continue
        base = news[1][factor] if news else 0.0
        if factor == "security" and conflict:
            base = combine_impacts([base, conflict[1]])
        mine = [e for e in evidence if e.factor == factor]
        official = [e.model_dump() for e in mine if e.verification_status == "official"]
        leads = [{"label": e.title, "subscore": None, "evidence_id": e.evidence_id}
                 for e in mine if e.verification_status != "official"][:4]
        partial = any(x is None for x in sources) or (news and news[2] != "ok") or (notes and notes[1] != "ok")
        factors[factor] = score_dated(factor, official, dates, "stale" if partial else "ok",
                                      "Some sources for this factor were missing or cached." if partial else "", base, leads)

    if (wb := result("World Bank", 1)) is not None:
        evidence += wb[0]
    factors["economic"] = FactorResult("economic", "context_only" if wb is not None else "unavailable", None, [],
                                       "Annual indicators. Shown for background and never scored.")

    risk = combine(factors, dates)
    m = metadata()
    return {
        "bundle_version": 1, "generated_at": checked, "chokepoint": {k: cp[k] for k in
            ("portname", "portid", "route", "reference_point", "monitoring_radius_km", "validation_status", "official_sources")},
        "risk_window": {"start": dates[0], "end": dates[-1]}, "forecast": forecast, "support_forecasts": support, "risk": risk,
        "evidence": [e.model_dump() for e in sorted(evidence, key=lambda e: (e.source_type == "economic", -e.impact))],
        "source_health": [h.as_dict() for h in health],
        "model": {"version": m["model_version"], "trained_at": m["trained_at"], "training_cutoff": m["training_cutoff"]},
    }


def today_utc() -> date:
    return _now().date()
