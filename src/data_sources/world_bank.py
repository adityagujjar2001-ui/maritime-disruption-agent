"""World Bank indicators: annual country context. Shown to the reader, weight zero in the index."""
from __future__ import annotations

from src.data_sources.http import fetch
from src.schemas.evidence import Evidence, make_id

INDICATORS = {"NE.TRD.GNFS.ZS": "Trade (% of GDP)", "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)"}


def _check(body) -> None:
    if not isinstance(body, list) or len(body) < 2:
        raise ValueError("World Bank returned a message instead of data")


def context(cp: dict, **kw) -> tuple[list[Evidence], str, str]:
    codes, out, status = ";".join(c["iso3"] for c in cp["countries"]), [], "ok"
    for code, label in INDICATORS.items():
        res = fetch(f"https://api.worldbank.org/v2/country/{codes}/indicator/{code}", {"format": "json", "mrnev": 1, "per_page": 50},
                    ttl_s=7 * 86400, max_stale_s=90 * 86400, check=_check, **kw)
        status = "stale" if res.status == "stale" else status
        for r in res.body[1] or []:
            if r.get("value") is None:
                continue
            iso = r.get("countryiso3code", "")
            out.append(Evidence(
                evidence_id=make_id("WB", iso, code), source_name="World Bank", source_type="economic", factor="economic",
                title=f"{r['country']['value']}: {label}", summary=f"{r['value']:.1f} in {r['date']}",
                url=f"https://data.worldbank.org/indicator/{code}?locations={r['country']['id']}", event_start=f"{r['date']}-01-01",
                event_end=f"{r['date']}-12-31", retrieved_at=res.fetched_at, source_confidence="high", verification_status="official",
                affected_chokepoints=[cp["portname"]], data_quality_flags=["annual_context_only"]))
    return out, status, ""
