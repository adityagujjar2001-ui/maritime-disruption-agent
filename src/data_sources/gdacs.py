"""GDACS disaster alerts near a chokepoint. Nearness is exposure, not proof of disruption."""
from __future__ import annotations

from datetime import date, timedelta

from config.settings import load_yaml
from src.data_sources.geo import distance_multiplier, haversine_km
from src.data_sources.http import fetch
from src.schemas.evidence import Evidence, make_id

URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
MAX_PAGES = 5
HAZARDS = {"EQ": "Earthquake", "TC": "Tropical cyclone", "FL": "Flood", "VO": "Volcano", "DR": "Drought", "TS": "Tsunami", "WF": "Wildfire"}


def _check(body) -> None:
    if not isinstance(body, dict) or "features" not in body:
        raise ValueError("GDACS response is not a feature collection")


def alerts(cp: dict, today: date, lookback_days: int = 10, **kw) -> tuple[list[Evidence], str, str]:
    params = {"eventlist": "EQ;TC;FL;VO;DR", "alertlevel": "red;orange;green", "pagesize": 100,
              "fromdate": str(today - timedelta(days=lookback_days)), "todate": str(today + timedelta(days=1))}
    features, truncated = [], False
    for page in range(1, MAX_PAGES + 1):
        res = fetch(URL, params | {"pagenumber": page}, ttl_s=3600, max_stale_s=24 * 3600, check=_check, **kw)
        features += res.body["features"]
        truncated = len(res.body["features"]) >= 100
        if not truncated:
            break
    cfg, pt, out = load_yaml("risk_weights.yaml")["disaster"], cp["reference_point"], {}
    for f in features:
        p, g = f.get("properties") or {}, f.get("geometry") or {}
        if g.get("type") != "Point":
            continue
        lon, lat = g["coordinates"][:2]
        km = haversine_km(pt["lat"], pt["lon"], lat, lon)
        mult = distance_multiplier(km, cp["monitoring_radius_km"], cfg["edge_multiplier"])
        if not mult:
            continue
        kind, level = p.get("eventtype", ""), p.get("episodealertlevel") or p.get("alertlevel") or "Green"
        current = str(p.get("iscurrent", "")).lower() == "true"
        impact = cfg["alert_level"].get(level.title(), 10) * cfg["hazard_multiplier"].get(kind, 0.5) * mult
        url = (p.get("url") or {}).get("report") or "https://www.gdacs.org/"
        e = Evidence(
            evidence_id=make_id("GD", kind, str(p.get("eventid")), cp["portid"]), source_name="GDACS", source_type="disaster",
            factor="disaster", title=p.get("name") or f"{HAZARDS.get(kind, kind)} alert",
            summary=(p.get("severitydata") or {}).get("severitytext") or p.get("description") or "", url=url,
            published_at=p.get("datemodified"), event_start=p.get("fromdate"),
            # An event GDACS still marks current may go on past its last update, so leave the end open.
            event_end=None if current else p.get("todate"), retrieved_at=res.fetched_at, latitude=lat, longitude=lon,
            distance_km=round(km), severity=level, event_type=HAZARDS.get(kind, kind), source_confidence="high",
            verification_status="official", affected_chokepoints=[cp["portname"]],
            data_quality_flags=["centre_point_distance_only"], impact=round(impact, 1))
        if e.evidence_id not in out or out[e.evidence_id].impact < e.impact:
            out[e.evidence_id] = e
    return (sorted(out.values(), key=lambda e: -e.impact), "stale" if res.status == "stale" else "ok",
            (res.detail + (f" Only the first {100 * MAX_PAGES} alerts were read." if truncated else "")).strip())
