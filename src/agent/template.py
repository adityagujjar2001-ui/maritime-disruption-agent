"""A complete report without any language model. Used when no LLM is set up or its draft cannot be verified."""
from __future__ import annotations

from typing import Any

from src.schemas.report import Claim, RouteImpact, SituationReport

NAMES = {"traffic": "Traffic", "operations": "Operational restrictions", "security": "Security", "disaster": "Natural hazards",
         "weather": "Weather", "economic": "Economic context"}
UNITS = {"wave_height_m": ("wave height", "m"), "wind_gust_kmh": ("wind gusts", "km/h"), "precipitation_mm": ("rainfall", "mm"),
         "visibility_min_m": ("minimum visibility", "m")}


def _computed(text: str) -> Claim:
    return Claim(text=text, basis="computed")


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def template_report(bundle: dict[str, Any]) -> SituationReport:
    fc, risk, name = bundle["forecast"], bundle["risk"], bundle["chokepoint"]["portname"]
    live, by_id = fc["window_mode"] == "live", {e["evidence_id"]: e for e in bundle["evidence"]}
    missing = [NAMES[f].lower() for f in risk["missing_factors"]]

    if risk["index"] is None:
        ex = [_computed(f"No risk index can be given for {name}: none of the scored factors had usable data.")]
    elif risk["band"] == "Insufficient data":
        ex = [_computed(f"There is too little evidence to rate {name}. The part that could be scored reaches {risk['index']} out of 100, "
                        "which must not be read as a low result.")]
    else:
        ex = [_computed(f"The disruption-risk index for {name} peaks at {risk['index']} out of 100 ({risk['band']}) on {risk['peak_date']}. "
                        f"The seven-day average is {risk['seven_day_average']}. This is an index, not a probability.")]
    if missing:
        ex.append(_computed(f"Missing from this assessment: {_join(missing)}. Missing data is not a sign of safety."))

    days = fc["days"]
    peak, low = max(days, key=lambda d: d["predicted"]), min(days, key=lambda d: d["predicted"])
    dev = fc["deviation_pct"]
    vs = "in line with" if abs(dev) < 5 else f"{abs(dev):g}% {'below' if dev < 0 else 'above'}"
    when = "The forecast" if live else (f"Traffic data is out of date: it ends on {fc['last_observation']}, {fc['data_age_days']} days ago. "
                                        "The forecast below covers days already in the past. It")
    tr = [_computed(f"{when} averages {fc['week_mean_predicted']} container vessels a day from {days[0]['date']} to {days[-1]['date']}, "
                    f"{vs} the normal {fc['week_mean_normal']}."),
          _computed(f"Daily values run from {low['predicted']} ({low['date']}) to {peak['predicted']} ({peak['date']}).")]
    gap = fc.get("structural_gap_pct")
    if gap is not None and gap < -25:
        tr.append(_computed(f"Traffic is also {abs(gap):g}% below its highest past yearly level of {fc['structural_reference']:g} vessels a day, "
                            "so part of the loss is already built into what counts as normal."))

    drivers, impact, weak = [], [], []
    ranked = sorted((k for k, f in risk["factors"].items() if f["contribution"]), key=lambda k: -risk["factors"][k]["contribution"])
    for k in ranked:
        f = risk["factors"][k]
        lead = f"{NAMES[k]}: {f['contribution']} points of the index (subscore {f['peak_subscore']} of 100)."
        if k == "traffic":
            drivers.append(_computed(lead + f" Forecast traffic is {abs(fc['deviation_pct']):g}% {'below' if fc['deviation_pct'] < 0 else 'above'} normal."))
            continue
        ids = [d["evidence_id"] for d in f["drivers"] if d.get("evidence_id") in by_id][:3]
        if k == "weather" and f["drivers"]:
            d = f["drivers"][0]
            label, unit = UNITS.get(d["label"], (d["label"], ""))
            drivers.append(Claim(text=f"{lead} The worst day is {d['date']}, with forecast {label} of {d['value']:g} {unit}.",
                                 basis="evidence", evidence_ids=ids[:1]))
        elif ids:
            top = by_id[ids[0]]
            verb = "Headline, not verified" if top["verification_status"] == "unverified" else "Leading item"
            drivers.append(Claim(text=f"{lead} {verb}: \u201c{top['title']}\u201d ({top['source_name']}).", basis="evidence", evidence_ids=ids))
        else:
            drivers.append(_computed(lead))
    if not drivers:
        drivers.append(_computed("No factor with usable data added to the index."))

    for e in bundle["evidence"]:
        if len(impact) >= 4:
            break
        if e["factor"] == "operations" and e["verification_status"] == "official" and e["event_type"] != "navigation_warning":
            impact.append(RouteImpact(text=f"\u201c{e['title']}\u201d is an official notice for this route and can directly change how many vessels pass.",
                                      basis="evidence", evidence_ids=[e["evidence_id"]], effect="direct"))
        elif e["factor"] == "disaster" and e["impact"] >= 15:
            impact.append(RouteImpact(text=f"\u201c{e['title']}\u201d is centred about {e['distance_km']:g} km from the reference point. "
                                      "Vessels may slow, wait or divert, but the alert does not itself show an effect on the route.",
                                      basis="evidence", evidence_ids=[e["evidence_id"]], effect="plausible_indirect"))
        elif e["factor"] == "security" and e["verification_status"] != "unverified":
            impact.append(RouteImpact(text=f"\u201c{e['title']}\u201d may lead carriers to delay or reroute. No effect on vessel counts is shown by this item alone.",
                                      basis="evidence", evidence_ids=[e["evidence_id"]], effect="plausible_indirect"))
    unverified = [e["evidence_id"] for e in bundle["evidence"] if e["verification_status"] == "unverified"]
    if unverified:
        weak.append(Claim(text="These items are single-source headlines. They were not confirmed against an official notice.",
                          basis="evidence", evidence_ids=unverified[:6]))
    if live and dev > -5 and any(risk["factors"][k]["contribution"] for k in ("security", "operations") if k in risk["factors"]):
        weak.append(_computed("External signals are raised while forecast traffic is close to normal. Either ships have not reacted yet, or the signals do not affect this route."))
    for k, f in risk["factors"].items():
        if f["status"] == "stale" and f["note"]:
            weak.append(_computed(f"{NAMES[k]}: some sources were missing or came from an older cached copy."))

    watch = [f"New notices from {s['name']}." for s in bundle["chokepoint"]["official_sources"]]
    watch.append("The next weekly PortWatch release, and whether observed counts fall inside the forecast band.")
    if "traffic" in risk["missing_factors"]:
        watch.insert(0, "Refresh the traffic data before relying on any traffic statement here.")
    if any(x in risk["missing_factors"] for x in ("security", "operations")):
        watch.append("Security and operational news, checked by hand until those sources respond.")
    watch.append("Wave, wind and visibility forecasts for the route as the week progresses.")
    return SituationReport(executive_assessment=ex, traffic_outlook=tr, risk_drivers=drivers, route_impact=impact,
                           conflicting_or_weak_evidence=weak, watchlist=watch[:5],
                           limitations=["The location is a single reference point, so conditions elsewhere along the route may differ."])
