"""Open-Meteo marine and weather forecasts, reduced to one row per day. Free tier is non-commercial; CC BY 4.0."""
from __future__ import annotations

from src.data_sources.http import Fetched, SourceUnavailable, fetch
from src.schemas.evidence import Evidence, make_id

MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"      # caps forecast_days at 8
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_HOURLY = "wave_height,swell_wave_height"
WEATHER_HOURLY = "wind_speed_10m,wind_gusts_10m,precipitation,visibility"


def _check(body) -> None:
    if not isinstance(body, dict) or body.get("error") or "hourly" not in body:
        raise ValueError(f"Open-Meteo error: {str(body)[:120]}")


def _daily(body: dict, var: str, how: str) -> dict[str, float]:
    days: dict[str, list[float]] = {}
    for t, v in zip(body["hourly"]["time"], body["hourly"].get(var) or []):
        if v is not None:
            days.setdefault(t[:10], []).append(float(v))
    f = {"max": max, "min": min, "sum": sum}[how]
    return {d: round(f(v), 2) for d, v in days.items()}


def daily_outlook(cp: dict, **kw) -> tuple[list[dict], str, str, list[Evidence]]:
    """Returns (days, status, detail, evidence). A missing half is reported, not filled in."""
    pt, canal = cp["reference_point"], cp["weather_profile"] == "canal"
    base = {"latitude": pt["lat"], "longitude": pt["lon"], "timezone": "GMT"}
    got: dict[str, Fetched] = {}
    detail = []
    jobs = {"weather": (WEATHER_URL, base | {"hourly": WEATHER_HOURLY, "forecast_days": 8})}
    if not canal:
        jobs["marine"] = (MARINE_URL, base | {"hourly": MARINE_HOURLY, "forecast_days": 8, "cell_selection": "sea"})
    for name, (url, params) in jobs.items():
        try:
            got[name] = fetch(url, params, ttl_s=3 * 3600, max_stale_s=24 * 3600, check=_check, **kw)
            if got[name].status == "stale":
                detail.append(f"{name}: cached copy from {got[name].fetched_at}")
        except SourceUnavailable as exc:
            detail.append(f"{name} unavailable: {exc}")
    if not got:
        raise SourceUnavailable("; ".join(detail))
    cols: dict[str, dict[str, float]] = {}
    if "weather" in got:
        b = got["weather"].body
        cols |= {"wind_speed_kmh": _daily(b, "wind_speed_10m", "max"), "wind_gust_kmh": _daily(b, "wind_gusts_10m", "max"),
                 "precipitation_mm": _daily(b, "precipitation", "sum"), "visibility_min_m": _daily(b, "visibility", "min")}
    if "marine" in got:
        b = got["marine"].body
        cols |= {"wave_height_m": _daily(b, "wave_height", "max"), "swell_height_m": _daily(b, "swell_wave_height", "max")}
        if not cols["wave_height_m"]:
            detail.append("marine: no wave values at this point")
    dates = sorted({d for c in cols.values() for d in c})
    days = [{"date": d} | {k: c.get(d) for k, c in cols.items()} for d in dates]
    first = next(iter(got.values()))
    ev = []
    units = {"wave_height_m": "m waves", "wind_gust_kmh": "km/h gusts", "precipitation_mm": "mm rain",
             "visibility_min_m": "m minimum visibility"}
    for d in days:
        d["evidence_id"] = make_id("WX", cp["portid"], d["date"])
        parts = [f"{d[k]:g} {u}" for k, u in units.items() if d.get(k) is not None]
        ev.append(Evidence(
            evidence_id=d["evidence_id"], source_name="Open-Meteo", source_type="weather", factor="weather",
            title=f"Forecast for {cp['portname']} on {d['date']}", summary=", ".join(parts),
            url="https://open-meteo.com/en/docs" if canal else "https://open-meteo.com/en/docs/marine-weather-api",
            published_at=None, event_start=d["date"], event_end=d["date"], retrieved_at=first.fetched_at,
            latitude=pt["lat"], longitude=pt["lon"], distance_km=0.0, event_type="forecast", source_confidence="medium",
            verification_status="reported", affected_chokepoints=[cp["portname"]],
            data_quality_flags=["model_forecast", "single_point"]))
    missing_half = len(got) < len(jobs) or ("marine" in got and not cols["wave_height_m"])
    status = "stale" if missing_half or any(g.status == "stale" for g in got.values()) else "ok"
    return days, status, "; ".join(detail), ev
