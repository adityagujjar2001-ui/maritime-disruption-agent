"""GDELT DOC 2.0 headlines as leads. A headline is never treated as a verified event.

Scoring: a headline counts only if it names the chokepoint and matches a category in risk_weights.yaml. Repeats and
syndicated copies are removed, older items decay, and the total is capped below what an official notice can reach.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from config.settings import load_yaml
from src.data_sources.http import fetch
from src.schemas.evidence import Evidence, make_id

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
TOPICS = ("attack OR attacked OR missile OR navy OR blockade OR seized OR piracy OR closure OR closed OR suspended OR "
          "grounding OR aground OR collision OR strike OR drought OR restrictions OR congestion OR rerouting OR reopens")


def _check(body) -> None:
    if not isinstance(body, dict):
        raise ValueError("GDELT did not return JSON")


def _words(title: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", title.lower()))


def deduplicate(articles: list[dict], threshold: float = 0.6) -> list[dict]:
    """Drops near-identical headlines, keeping the earliest and listing every domain that carried it."""
    kept: list[dict] = []
    for a in sorted(articles, key=lambda x: x.get("seendate", "")):
        w = _words(a.get("title", ""))
        for k in kept:
            union = w | k["_w"]
            if union and len(w & k["_w"]) / len(union) >= threshold:
                k["domains"].add(a.get("domain", ""))
                break
        else:
            kept.append(a | {"_w": w, "domains": {a.get("domain", "")}})
    return kept


def classify(title: str, cp: dict) -> tuple[str, str, float, bool] | None:
    """(category, factor, severity, easing), or None when the headline is not about this chokepoint."""
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", title.lower()) + " "
    if not any(f" {term} " in t for term in (re.sub(r"[^a-z0-9 ]+", " ", x) for x in cp["title_terms"])):
        return None
    cfg = load_yaml("risk_weights.yaml")["news"]
    hits = [(c["severity"], name, c["factor"]) for name, c in cfg["categories"].items() if any(f" {w} " in t for w in c["terms"])]
    if not hits:
        return None
    sev, name, factor = max(hits)
    return name, factor, sev, any(f" {w} " in t for w in cfg["easing_terms"])


def _seen(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def headlines(cp: dict, now: datetime, **kw) -> tuple[list[Evidence], dict[str, float], str, str]:
    """Returns (evidence, level per factor 0-100, status, detail)."""
    cfg = load_yaml("risk_weights.yaml")["news"]
    terms = " OR ".join(f'"{t}"' for t in cp["search_terms"])
    place = f"({terms})" if len(cp["search_terms"]) > 1 else terms
    params = {"query": f"{place} ({TOPICS}) sourcelang:english", "mode": "artlist", "format": "json", "maxrecords": 250,
              "timespan": f"{cfg['lookback_days']}d", "sort": "datedesc"}
    # GDELT asks for at most one request every five seconds.
    res = fetch(URL, params, ttl_s=3600, max_stale_s=24 * 3600, min_interval=5.5, check=_check, **kw)
    items, strength, domains = [], {"security": 0.0, "operations": 0.0}, {"security": set(), "operations": set()}
    for a in deduplicate([x for x in res.body.get("articles", []) if x.get("title") and x.get("url") and x.get("seendate")]):
        c = classify(a["title"], cp)
        if c is None:
            continue
        name, factor, sev, easing = c
        age = max((now - _seen(a["seendate"])).total_seconds() / 86400, 0)
        weight = sev * 0.5 ** (age / cfg["half_life_days"]) * (cfg["easing_multiplier"] if easing else 1)
        strength[factor] += weight
        domains[factor] |= a["domains"]
        n = len(a["domains"])
        items.append(Evidence(
            evidence_id=make_id("NW", a["url"]), source_name=a.get("domain") or "GDELT", source_type="news", factor=factor,
            title=a["title"].strip(), url=a["url"], published_at=_seen(a["seendate"]).isoformat(), retrieved_at=res.fetched_at,
            event_type=name + (" (easing)" if easing else ""), severity=None,
            summary=f"Headline only, indexed by GDELT. Carried by {n} domain{'s' if n > 1 else ''}.",
            source_confidence="medium" if n >= cfg["min_domains"] else "low",
            verification_status="corroborated" if n >= cfg["min_domains"] else "unverified",
            affected_chokepoints=[cp["portname"]],
            data_quality_flags=["headline_only", "event_date_unknown", "published_at_is_first_seen"], impact=round(100 * weight, 1)))
    levels = {}
    for factor, s in strength.items():
        ceiling = cfg["ceiling_corroborated"] if len(domains[factor]) >= cfg["min_domains"] else cfg["ceiling_uncorroborated"]
        levels[factor] = round(ceiling * (1 - math.exp(-s / cfg["saturation"])), 1)
    return sorted(items, key=lambda e: -e.impact)[:40], levels, "stale" if res.status == "stale" else "ok", res.detail
