"""Checks a drafted report against the bundle. Anything it cannot trace is a failure, not a warning."""
from __future__ import annotations

import json
import re
from typing import Any

from src.schemas.report import SituationReport

_MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august", "september",
                                       "october", "november", "december"), 1)}
_M = "|".join(m for m in _MONTHS) + "|" + "|".join(m[:3] for m in _MONTHS if m != "may")
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)(?:T[\d:.]+(?:Z|[+-]\d\d:?\d\d)?)?")
_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_M})\.?(?:,?\s+(20\d\d))?\b", re.I)
_MDY = re.compile(rf"\b({_M})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(20\d\d))?", re.I)
_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
_PROBABILITY = re.compile(r"\b(probabilit|likelihood|odds|chance)\w*", re.I)
_NEGATED = re.compile(r"\b(not|never|rather than|isn't)\b[^.]{0,30}\b(probabilit|likelihood|odds|chance)", re.I)
_UNITS = re.compile(r"\bTEUs?\b|\b(?:number of|count of|\d+)\s+(?:shipping )?containers\b", re.I)
_REASSURE = re.compile(r"\b(no (?:threat|danger|risk(?! index))|risk is (?:low|minimal|negligible)|safe to (?:transit|sail|proceed))\b", re.I)
ALWAYS_OK = {0.0, 1.0, 2.0, 3.0, 7.0, 14.0, 80.0, 100.0}       # window lengths, the band level, the index scale


def _month(name: str) -> int:
    return next(i for m, i in _MONTHS.items() if m.startswith(name.lower()[:3]))


def dates_in(text: str) -> tuple[set[tuple[int | None, int, int]], str]:
    """(year or None, month, day) for each date, plus the text with the dates removed."""
    found = set()
    for pat, order in ((_ISO, "ymd"), (_DMY, "dmy"), (_MDY, "mdy")):
        for m in pat.findall(text):
            if order == "ymd":
                found.add((int(m[0]), int(m[1]), int(m[2])))
            elif order == "dmy":
                found.add((int(m[2]) if m[2] else None, _month(m[1]), int(m[0])))
            else:
                found.add((int(m[2]) if m[2] else None, _month(m[0]), int(m[1])))
        text = pat.sub(" ", text)
    return found, text


def numbers_in(text: str) -> set[float]:
    return {float(n.replace(",", "").rstrip(".")) for n in _NUM.findall(text.replace("\u2212", "-"))}


def _walk(x: Any):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)
    elif x is not None and not isinstance(x, bool):
        yield x


def _facts(obj: Any) -> tuple[set[float], set[tuple[int, int, int]]]:
    nums, dates = set(), set()
    for v in _walk(obj):
        if isinstance(v, (int, float)):
            nums.add(float(v))
        else:
            d, rest = dates_in(str(v))
            dates |= {(y, m, dd) for y, m, dd in d}
            nums |= numbers_in(rest)
    return nums, dates


def _number_ok(n: float, allowed: set[float]) -> bool:
    if n in ALWAYS_OK:
        return True
    # Sign may be carried by the words ("66% below normal"), and a whole-number rounding of a stated value is fine.
    return any(abs(abs(n) - abs(a)) < 1e-6 or (float(n).is_integer() and abs(abs(n) - abs(a)) <= 0.5) or
               abs(abs(n) - abs(a) * 100) < 1e-6 for a in allowed)


def validate_report(report: SituationReport, bundle: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    by_id = {e["evidence_id"]: e for e in bundle["evidence"]}
    computed = {k: bundle[k] for k in ("forecast", "support_forecasts", "risk", "risk_window")}
    base_n, base_d = _facts(computed)
    cp_n, _ = _facts(bundle["chokepoint"])

    def check_text(where: str, text: str, nums: set[float], dates: set[tuple]) -> None:
        if re.search(r"https?://|www\.", text):
            problems.append(f"{where}: contains a URL; links are added from evidence_ids")
        if _PROBABILITY.search(_NEGATED.sub(" ", text)):
            problems.append(f"{where}: describes the result as a probability or chance")
        if _UNITS.search(text):
            problems.append(f"{where}: calls vessels containers or TEU")
        if _REASSURE.search(text):
            problems.append(f"{where}: gives reassurance the evidence cannot support")
        found, rest = dates_in(text)
        for y, m, d in found:
            if not any((y is None or y == yy) and m == mm and d == dd for yy, mm, dd in dates):
                problems.append(f"{where}: date {d}/{m}{f'/{y}' if y else ''} is not in the data")
        for n in numbers_in(rest):
            if not _number_ok(n, nums) and not (2000 <= n <= 2100 and any(yy == n for yy, _, _ in dates)):
                problems.append(f"{where}: number {n:g} is not in the data")

    sections = {"executive_assessment": report.executive_assessment, "traffic_outlook": report.traffic_outlook,
                "risk_drivers": report.risk_drivers, "route_impact": report.route_impact,
                "conflicting_or_weak_evidence": report.conflicting_or_weak_evidence}
    for name, claims in sections.items():
        for i, c in enumerate(claims, 1):
            where = f"{name}[{i}]"
            unknown = [x for x in c.evidence_ids if x not in by_id]
            if unknown:
                problems.append(f"{where}: unknown evidence_id {', '.join(unknown)}")
            if c.basis == "evidence" and not c.evidence_ids:
                problems.append(f"{where}: an outside fact without an evidence_id")
            cited = [by_id[x] for x in c.evidence_ids if x in by_id]
            if any(not str(e.get("url", "")).startswith("http") for e in cited):
                problems.append(f"{where}: cites a record without a source URL")
            n, d = _facts(cited)
            check_text(where, c.text, base_n | cp_n | n, base_d | d)
    for name, lines in (("watchlist", report.watchlist), ("limitations", report.limitations)):
        for i, t in enumerate(lines, 1):
            check_text(f"{name}[{i}]", t, base_n | cp_n, base_d)
    if not report.executive_assessment or not report.risk_drivers or not report.watchlist:
        problems.append("report: executive_assessment, risk_drivers and watchlist must not be empty")
    text = json.dumps(report.model_dump()).lower()
    if bundle["forecast"]["window_mode"] == "historical" and not re.search(r"out of date|outdated|stale|in the past|\bold\b", text):
        problems.append("report: does not say that the traffic data is out of date")
    missing = [f for f in bundle["risk"]["missing_factors"]]
    if missing and not any(w in text for w in ("missing", "unavailable", "not available", "could not be reached", "insufficient", "incomplete")):
        problems.append(f"report: does not mention missing sources ({', '.join(missing)})")
    return problems
