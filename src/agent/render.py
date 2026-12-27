"""Turns a verified report plus the bundle into Markdown. All figures in tables come from the bundle."""
from __future__ import annotations

from typing import Any

from src.agent.report_agent import ReportResult
from src.agent.template import NAMES
from src.schemas.report import Claim

DISCLAIMER = ("Experimental decision support. Not an official navigation or safety advisory. The risk index is not a probability, and its "
              "external factors have not been calibrated. Follow maritime authorities.")


def safe(text: Any) -> str:
    """Third-party titles end up in Markdown and tables: neutralise links, HTML and cell breaks."""
    t = " ".join(str(text if text is not None else "").split())
    for a, b in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ("[", "\\["), ("]", "\\]"), ("|", "\\|"), ("`", "'")):
        t = t.replace(a, b)
    return t.replace("://", "&#58;//")          # stop bare URLs in headlines turning into links


def _url(u: str) -> str:
    return u.replace(" ", "%20").replace("(", "%28").replace(")", "%29").replace("<", "%3C").replace(">", "%3E")


def to_markdown(result: ReportResult, bundle: dict[str, Any]) -> str:
    r, fc, risk, cp = result.report, bundle["forecast"], bundle["risk"], bundle["chokepoint"]
    ev = {e["evidence_id"]: e for e in bundle["evidence"]}
    order: list[str] = []

    def line(c: Claim) -> str:
        marks = []
        for i in c.evidence_ids:
            if i not in order:
                order.append(i)
            marks.append(f"[[{order.index(i) + 1}]]({_url(ev[i]['url'])})")
        return safe(c.text) + (" " + " ".join(marks) if marks else "")

    idx = "n/a" if risk["index"] is None else f"{risk['index']} / 100"
    out = [f"# {cp['portname']}: situation report", f"*{bundle['risk_window']['start']} to {bundle['risk_window']['end']}. Generated {bundle['generated_at']}.*", "",
           "| Risk index | Band | Peak date | Evidence completeness |", "|---|---|---|---|",
           f"| {idx} | {risk['band']} | {risk['peak_date'] or 'n/a'} | {round(100 * risk['completeness'])}% |", "", "## Assessment", ""]
    out += [line(c) + "\n" for c in r.executive_assessment]
    title = "Traffic outlook" if fc["window_mode"] == "live" else "Traffic outlook (out of date)"
    out += [f"## {title}", ""] + [line(c) + "\n" for c in r.traffic_outlook]
    out += ["| Date | Predicted container vessels | 80% band | Normal |", "|---|---:|---:|---:|"]
    out += [f"| {d['date']} | {d['predicted']} | {d['low80']} to {d['high80']} | {d['normal']} |" for d in fc["days"]]
    out += ["", "## Main risk drivers", ""] + [f"{i}. {line(c)}" for i, c in enumerate(r.risk_drivers, 1)]
    if r.route_impact:
        out += ["", "## What it could mean for the route", ""]
        out += [f"- **{'Direct' if c.effect == 'direct' else 'Plausible, indirect'}:** {line(c)}" for c in r.route_impact]
    if r.conflicting_or_weak_evidence:
        out += ["", "## Weak or conflicting evidence", ""] + [f"- {line(c)}" for c in r.conflicting_or_weak_evidence]
    out += ["", "## Watch next", ""] + [f"- {safe(w)}" for w in r.watchlist]
    if order:
        out += ["", "## Evidence cited", "", "| # | Source | Item | Event date | Published | Distance | Status |", "|---|---|---|---|---|---|---|"]
        for n, i in enumerate(order, 1):
            e = ev[i]
            km = f"{e['distance_km']:g} km" if e["distance_km"] is not None else "n/a"
            out.append(f"| {n} | {safe(e['source_name'])} | [{safe(e['title'])}]({_url(e['url'])}) | {(e['event_start'] or 'unknown')[:10]} | "
                       f"{(e['published_at'] or 'unknown')[:10]} | {km} | {e['verification_status']} |")
    bad = [h for h in bundle["source_health"] if h["status"] in ("stale", "unavailable", "not_fetched")]
    out += ["", "## Limits of this report", ""]
    out += [f"- Traffic data ends {fc['last_observation']} ({fc['data_age_days']} days before this report)."]
    if risk["missing_factors"]:
        out.append(f"- Not scored, because no usable data was retrieved: {', '.join(NAMES[f].lower() for f in risk['missing_factors'])}.")
    if bad:
        out.append("- Sources with problems: " + "; ".join(f"{h['source']} ({h['status'].replace('_', ' ')})" for h in bad) + ".")
    out += [f"- {safe(x)}" for x in r.limitations]
    out += [f"- {DISCLAIMER}", "", f"*Text: {'language model, checked against the evidence' if result.author == 'llm' else 'fixed template, no language model'}. "
            f"Forecast model {bundle['model']['version']}, trained to {bundle['model']['training_cutoff']}.*"]
    return "\n".join(out)
