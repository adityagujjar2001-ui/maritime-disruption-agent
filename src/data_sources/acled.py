"""Optional ACLED conflict data (needs a myACLED account). Read it as regional security pressure.

Uses the README's method: log(1+events) x type weight x exp(-distance/150 km), 14-day half-life.
"""
from __future__ import annotations

import math
import time
from datetime import date, timedelta

import requests

from config.settings import get_secret, load_yaml
from src.data_sources.geo import haversine_km
from src.data_sources.http import SourceUnavailable, fetch
from src.schemas.evidence import Evidence, make_id

TOKEN_URL, READ_URL = "https://acleddata.com/oauth/token", "https://acleddata.com/api/acled/read"
_token: dict = {}


def configured() -> bool:
    return bool(get_secret("ACLED_EMAIL") and get_secret("ACLED_PASSWORD"))


def _bearer() -> str:
    if _token.get("until", 0) > time.time():
        return _token["value"]
    try:
        r = requests.post(TOKEN_URL, timeout=25, data={"username": get_secret("ACLED_EMAIL"), "password": get_secret("ACLED_PASSWORD"),
                                                       "grant_type": "password", "client_id": "acled", "scope": "authenticated"})
        r.raise_for_status()
        body = r.json()
        _token.update(value=body["access_token"], until=time.time() + int(body.get("expires_in", 86400)) - 600)
    except (requests.RequestException, KeyError, ValueError) as exc:
        raise SourceUnavailable(f"ACLED sign-in failed: {type(exc).__name__}") from None      # never echo credentials
    return _token["value"]


def _check(body) -> None:
    if not isinstance(body, dict) or body.get("status") != 200 or "data" not in body:
        raise ValueError("ACLED returned an error")


def pressure(cp: dict, today: date, lookback_days: int = 42, **kw) -> tuple[list[Evidence], float, str, str]:
    """Returns (evidence, security level 0-100, status, detail)."""
    cfg, pt = load_yaml("risk_weights.yaml")["acled"], cp["reference_point"]
    params = {"_format": "json", "limit": 5000, "event_date": f"{today - timedelta(days=lookback_days)}|{today}",
              "event_date_where": "BETWEEN", "country": ":OR:country=".join(c["name"] for c in cp["countries"]),
              "fields": "event_id_cnty|event_date|event_type|sub_event_type|country|location|latitude|longitude|fatalities"}
    res = fetch(READ_URL, params, ttl_s=12 * 3600, max_stale_s=7 * 86400, check=_check, headers={"Authorization": f"Bearer {_bearer()}"}, **kw)
    groups: dict[tuple, list[dict]] = {}
    for r in res.body["data"]:
        km = haversine_km(pt["lat"], pt["lon"], float(r["latitude"]), float(r["longitude"]))
        if km <= cp["monitoring_radius_km"]:
            groups.setdefault((r["event_date"], r["event_type"], r.get("location", "")), []).append(r | {"km": km})
    total, out = 0.0, []
    for (day, kind, place), rows in groups.items():
        km, age = min(r["km"] for r in rows), (today - date.fromisoformat(day)).days
        deaths = sum(int(r.get("fatalities") or 0) for r in rows)
        w = (math.log1p(len(rows)) * cfg["type_weight"].get(kind, 0.3) * (1 + 0.2 * math.log1p(deaths))
             * math.exp(-km / cfg["distance_scale_km"]) * 0.5 ** (max(age, 0) / cfg["half_life_days"]))
        total += w
        out.append(Evidence(
            evidence_id=make_id("AC", day, kind, place), source_name="ACLED", source_type="conflict", factor="security",
            title=f"{kind} near {place}, {rows[0].get('country', '')}",
            summary=f"{len(rows)} recorded event(s), {deaths} reported fatalities.", url="https://acleddata.com/",
            published_at=None, event_start=day, event_end=day, retrieved_at=res.fetched_at, latitude=float(rows[0]["latitude"]),
            longitude=float(rows[0]["longitude"]), distance_km=round(km), severity=kind, event_type=kind, source_confidence="high",
            verification_status="corroborated", affected_chokepoints=[cp["portname"]], data_quality_flags=["land_conflict_proxy"],
            impact=round(100 * w / cfg["saturation"], 1)))
    level = round(100 * (1 - math.exp(-total / cfg["saturation"])), 1)
    return sorted(out, key=lambda e: -e.impact)[:10], level, res.status, res.detail
