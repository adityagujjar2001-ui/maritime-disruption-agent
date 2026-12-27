"""Official notices. Three routes, from most to least dependable:

  manual   config/manual_notices.yaml, entries a person copied from an authority page (always works)
  nga      NGA broadcast navigation warnings as JSON (endpoint shape taken from third-party client code)
  marad    U.S. maritime advisories, read from the listing page by link pattern (breaks if the page changes)

None of the canal or strait authorities for these eight routes offers a documented free API, so coverage is best
effort. If every automatic route fails and there are no manual notices, the result is 'unavailable', not 'quiet'.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timezone

import yaml

from config.settings import MANUAL_NOTICES, load_yaml
from src.data_sources.geo import distance_multiplier, haversine_km
from src.data_sources.http import SourceUnavailable, fetch
from src.schemas.evidence import Evidence, make_id

NGA_URL = "https://msi.nga.mil/api/publications/broadcast-warn"
MARAD_URL = "https://www.maritime.dot.gov/msci-advisories"
_POS = re.compile(r"(\d{1,2})-(\d{2}(?:\.\d+)?)([NS])\s+(\d{1,3})-(\d{2}(?:\.\d+)?)([EW])")
_HAZARD = re.compile(r"MISSILE|ROCKET|GUNNERY|MINE|ATTACK|HAZARDOUS OPERATIONS|CLOSED|PROHIBITED|EXERCISE|WRECK|AGROUND|DRIFTING", re.I)


def parse_positions(text: str) -> list[tuple[float, float]]:
    """'12-34.5N 043-21.0E' -> (12.575, 43.35)"""
    out = []
    for a, b, ns, c, d, ew in _POS.findall(text):
        lat, lon = int(a) + float(b) / 60, int(c) + float(d) / 60
        out.append((lat if ns == "N" else -lat, lon if ew == "E" else -lon))
    return out


def nga_time(text: str | None) -> str | None:
    """'081653Z MAY 2024' -> ISO 8601; None when it does not parse."""
    try:
        return datetime.strptime(str(text).strip().title(), "%d%H%Mz %b %Y").replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        return None


def manual(cp: dict, today: date) -> list[Evidence]:
    if not MANUAL_NOTICES.exists():
        return []
    sev, sec = (load_yaml("risk_weights.yaml")["notices"][k] for k in ("severity", "security_types"))
    out = []
    for n in (yaml.safe_load(MANUAL_NOTICES.read_text(encoding="utf-8")) or {}).get("notices") or []:
        end = str(n["effective_to"]) if n.get("effective_to") else None
        if n["portname"] != cp["portname"] or (end and end < str(today)) or str(n["published_at"]) > str(today):
            continue
        kind = n.get("type", "other")
        out.append(Evidence(
            evidence_id=make_id("ON", n["url"], n["title"]), source_name=n["source"], source_type="operations",
            factor="security" if kind in sec else "operations", title=n["title"], summary=n.get("summary", ""), url=n["url"],
            published_at=str(n["published_at"]), event_start=str(n.get("effective_from") or n["published_at"]), event_end=end,
            retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), event_type=kind, source_confidence="high",
            verification_status="official", affected_chokepoints=[cp["portname"]], data_quality_flags=["entered_by_hand"],
            impact=float(sev.get(kind, sev["other"]))))
    return out


def _check_nga(body) -> None:
    if not isinstance(body, dict) or "broadcast-warn" not in body:
        raise ValueError("NGA response has no broadcast-warn list")


def nga(cp: dict, **kw) -> tuple[list[Evidence], str]:
    res = fetch(NGA_URL, {"output": "json", "status": "active"}, ttl_s=3 * 3600, max_stale_s=48 * 3600, check=_check_nga, **kw)
    cfg, edge = load_yaml("risk_weights.yaml")["notices"]["severity"], load_yaml("risk_weights.yaml")["disaster"]["edge_multiplier"]
    pt, out = cp["reference_point"], []
    for w in res.body["broadcast-warn"]:
        text = " ".join(str(w.get("text", "")).split())
        pos = parse_positions(text)
        if not pos or not _HAZARD.search(text):
            continue
        km, (lat, lon) = min((haversine_km(pt["lat"], pt["lon"], *p), p) for p in pos)
        mult = distance_multiplier(km, cp["monitoring_radius_km"], edge)
        if not mult:
            continue
        number = f"{w.get('navArea', '')} {w.get('msgNumber', '')}/{w.get('msgYear', '')}".strip()
        out.append(Evidence(
            evidence_id=make_id("NG", number, cp["portid"]), source_name="NGA Maritime Safety Information", source_type="operations",
            factor="operations", title=f"Navigation warning {number}", summary=text[:300], url="https://msi.nga.mil/NavWarnings",
            published_at=nga_time(w.get("issueDate")), retrieved_at=res.fetched_at, latitude=round(lat, 3), longitude=round(lon, 3),
            distance_km=round(km), event_type="navigation_warning", source_confidence="high", verification_status="official",
            affected_chokepoints=[cp["portname"]], data_quality_flags=["nearest_position_in_text"],
            impact=round(cfg["navigation_warning"] * mult, 1)))
    # Routine warnings pile up near busy straits; the five closest are enough to inform the score.
    return sorted(out, key=lambda e: e.distance_km)[:5], res.status


def _check_marad(text: str) -> None:
    if "/msci/20" not in text:
        raise ValueError("MARAD page has no advisory links")


def marad(cp: dict, today: date, **kw) -> tuple[list[Evidence], str]:
    res = fetch(MARAD_URL, kind="text", ttl_s=6 * 3600, max_stale_s=72 * 3600, check=_check_marad, **kw)
    sev, out, seen = load_yaml("risk_weights.yaml")["notices"]["severity"]["security_advisory"], [], set()
    for slug, label in re.findall(r'href="[^"]*(/msci/20\d\d-\d{3}[a-z]?-[^"#?]+)"[^>]*>\s*([^<]{5,200})<', res.body, re.I):
        year = int(slug[6:10])
        name = " ".join(label.split())
        words = " " + re.sub(r"[^a-z0-9 ]+", " ", (name + " " + slug.replace("-", " ")).lower()) + " "
        if slug in seen or year < today.year - 1 or not any(re.sub(r"[^a-z0-9 ]+", " ", t) in words for t in cp["title_terms"]):
            continue
        seen.add(slug)
        out.append(Evidence(
            evidence_id=make_id("MA", slug), source_name="U.S. MARAD", source_type="operations", factor="security", title=name,
            url="https://www.maritime.dot.gov" + slug, published_at=None, retrieved_at=res.fetched_at,
            event_type="security_advisory", source_confidence="high", verification_status="official",
            affected_chokepoints=[cp["portname"]], data_quality_flags=["publication_date_not_on_listing", "check_expiry_on_page"],
            impact=float(sev) * (1.0 if year == today.year else 0.5)))
    return out[:5], res.status


def notices(cp: dict, today: date, **kw) -> tuple[list[Evidence], str, str]:
    items, ok, notes = manual(cp, today), 0, []
    n_manual = len(items)
    for name, call in (("NGA", lambda: nga(cp, **kw)), ("MARAD", lambda: marad(cp, today, **kw))):
        try:
            got, status = call()
            items += got
            ok += 1
            if status == "stale":
                notes.append(f"{name}: cached copy")
        except SourceUnavailable as exc:
            notes.append(f"{name} unavailable: {exc}")
    if not ok and not n_manual:
        raise SourceUnavailable("; ".join(notes))
    return items, "ok" if ok == 2 and not notes else "stale", "; ".join(notes)
