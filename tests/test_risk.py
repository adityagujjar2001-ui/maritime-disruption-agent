import math

import pytest

from src.risk.backtest import last_visible_day
from src.risk.scoring import FactorResult, band_for, combine, config, ramp, score_dated, score_weather

DATES = [f"2026-07-{d}" for d in range(15, 22)]


def f(name, v, status="ok"):
    return FactorResult(name, status, [v] * 7)


def full(**v):
    return {k: f(k, v.get(k, 0.0)) for k in ("traffic", "security", "operations", "weather", "disaster")}


def test_same_inputs_same_score_and_contributions_sum_to_index():
    a, b = combine(full(traffic=50, weather=40), DATES), combine(full(traffic=50, weather=40), DATES)
    assert a == b
    assert sum(x["contribution"] or 0 for x in a["factors"].values()) == pytest.approx(a["index"], abs=0.2)
    assert a["index"] == pytest.approx(100 * (1 - (1 - .85 * .5) * (1 - .5 * .4)), abs=0.1) and a["is_probability"] is False


def test_one_severe_factor_is_not_diluted():
    assert combine(full(operations=100), DATES)["band"] == "Critical"
    assert combine(full(traffic=100), DATES)["index"] == 85


def test_index_never_falls_when_a_factor_rises():
    vals = [combine(full(traffic=30, security=s), DATES)["index"] for s in range(0, 101, 10)]
    assert vals == sorted(vals)


def test_missing_factor_is_not_zero_risk():
    part = full(traffic=5) | {"security": FactorResult("security", "unavailable"), "operations": FactorResult("operations", "unavailable"),
                              "weather": FactorResult("weather", "unavailable")}
    r = combine(part, DATES)
    assert r["band"] == "Insufficient data" and r["evidence_level"] == "insufficient"
    assert set(r["missing_factors"]) == {"security", "operations", "weather"} and r["factors"]["security"]["contribution"] is None
    none = combine({k: FactorResult(k, "unavailable") for k in full()}, DATES)
    assert none["index"] is None and none["band"] == "Insufficient data" and none["completeness"] == 0


def test_high_score_on_partial_evidence_is_still_shown():
    part = full(traffic=95) | {k: FactorResult(k, "unavailable") for k in ("security", "operations", "weather", "disaster")}
    assert combine(part, DATES)["band"] == "Critical"


def test_stale_counts_half_towards_completeness():
    r = combine(full() | {"security": f("security", 10, "stale")}, DATES)
    assert r["completeness"] == pytest.approx(0.9) and r["stale_factors"] == ["security"]


def test_bands():
    assert [band_for(x) for x in (0, 29.9, 30, 59.9, 60, 79.9, 80, 100)] == ["Low", "Low", "Moderate", "Moderate", "High", "High", "Critical", "Critical"]


def test_ramp_both_directions():
    assert ramp(3, [[2, 0], [4, 100]]) == 50 and ramp(99, [[2, 0], [4, 100]]) == 100
    vis = config()["weather"]["visibility_min_m"]["canal"]
    assert ramp(50, vis) == 75 and ramp(5000, vis) == 0 and ramp(None, vis) is None and ramp(math.nan, vis) is None


def test_weather_gap_days_use_the_worst_known_value():
    days = [{"date": d, "wind_gust_kmh": 120 if i == 0 else None} for i, d in enumerate(DATES)]
    r = score_weather(days, "strait")
    assert r.daily == [80] * 7 and "6 day(s)" in r.note
    assert score_weather([{"date": d} for d in DATES], "strait").status == "unavailable"


def test_dated_items_score_only_on_their_days_and_duplicates_compound():
    item = {"title": "t", "impact": 50, "event_start": "2026-07-17", "event_end": "2026-07-18", "evidence_id": "x"}
    assert score_dated("operations", [item], DATES, "ok").daily == [0, 0, 50, 50, 0, 0, 0]
    assert score_dated("operations", [item, item], DATES, "ok").daily[2] == 75


def test_publication_clock():
    import pandas as pd
    assert last_visible_day(pd.Timestamp("2026-12-15")) == pd.Timestamp("2026-12-13")     # Tuesday: fresh data
    assert last_visible_day(pd.Timestamp("2026-12-14")) == pd.Timestamp("2026-12-06")     # Monday: eight days old
    assert last_visible_day(pd.Timestamp("2026-12-20")) == pd.Timestamp("2026-12-13")
