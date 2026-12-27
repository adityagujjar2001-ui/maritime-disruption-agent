import numpy as np
import pandas as pd
import pytest
import requests

from config.settings import get_chokepoint
from src.data_sources import gdacs, gdelt, http, open_meteo, operational_notices, portwatch
from src.data_sources.http import SourceUnavailable
from src.data_sources.traffic_store import REQUIRED, SchemaError, validate
from tests.fakes import NOW, Response, article, gdacs_feature, nga_warning, router, weather_body

HORMUZ, PANAMA = get_chokepoint("Strait of Hormuz"), get_chokepoint("Panama Canal")


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(http.time, "sleep", lambda s: None)


def use(monkeypatch, **overrides):
    monkeypatch.setattr(http.requests, "get", router({k.replace("__", ".").replace("_", "-"): v for k, v in overrides.items()}))


# ---- HTTP layer
def test_retry_then_success(monkeypatch, tmp_path):
    calls = []
    def get(url, **kw):
        calls.append(1)
        return Response({}, 429) if len(calls) < 3 else Response({"ok": 1})
    monkeypatch.setattr(http.requests, "get", get)
    assert http.fetch("https://x.test/a", cache_dir=tmp_path).body == {"ok": 1} and len(calls) == 3


def test_failure_serves_stale_cache_marked_stale(monkeypatch, tmp_path):
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: Response({"v": 1}))
    http.fetch("https://x.test/a", cache_dir=tmp_path)
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("slow")))
    got = http.fetch("https://x.test/a", cache_dir=tmp_path, ttl_s=0)
    assert got.status == "stale" and got.body == {"v": 1}


def test_failure_without_cache_raises_instead_of_returning_empty(monkeypatch, tmp_path):
    for bad in (Response({}, 500), Response(ValueError("not json")), Response({}, 404)):
        monkeypatch.setattr(http.requests, "get", lambda *a, _b=bad, **k: _b)
        with pytest.raises(SourceUnavailable):
            http.fetch("https://x.test/b", cache_dir=tmp_path)


def test_tokens_never_reach_the_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: Response({"v": 1}))
    http.fetch("https://x.test/a", cache_dir=tmp_path, headers={"Authorization": "Bearer SECRET"})
    assert all("SECRET" not in p.read_text() and "SECRET" not in p.name for p in tmp_path.iterdir())


# ---- PortWatch
def eight(traffic, ports):
    return traffic[traffic["portname"].isin(ports)]


def test_arcgis_error_inside_http_200_is_a_failure(monkeypatch, tmp_path):
    err = Response({"error": {"code": 400, "message": "Cannot perform query. Invalid query parameters."}})
    monkeypatch.setattr(http.requests, "get", lambda *a, **k: err)
    with pytest.raises(SourceUnavailable):
        portwatch.fetch_query(pd.Timestamp("2026-06-01"), cache_dir=tmp_path)


def test_query_pages_through_all_rows(monkeypatch, tmp_path, traffic, ports):
    rows = eight(traffic, ports)
    rows = rows[rows["date"] >= "2026-07-01"].assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"))[REQUIRED].to_dict("records")
    def get(url, params=None, **k):
        a = params["resultOffset"]
        page = rows[a:a + 40]
        return Response({"features": [{"attributes": r} for r in page], "exceededTransferLimit": a + 40 < len(rows)})
    monkeypatch.setattr(http.requests, "get", get)
    assert len(portwatch.fetch_query(pd.Timestamp("2026-07-01"), cache_dir=tmp_path)) == len(rows)


def extended(traffic, ports, days=7):
    old = eight(traffic, ports)
    last = old[old["date"] == old["date"].max()]
    new = pd.concat([old[old["date"] >= "2026-06-10"]] + [last.assign(date=last["date"] + pd.Timedelta(days=i)) for i in range(1, days + 1)])
    return old, new


def test_merge_adds_rows_and_counts_revisions(traffic, ports):
    old, new = extended(traffic, ports)
    i = new.index[0]
    new = new.reset_index(drop=True)
    new.loc[0, "n_total"] += 5
    merged, stats = portwatch.merge_refresh(old, new)
    assert stats == {"rows_added": 56, "rows_revised": 1}
    assert not merged.duplicated(["portid", "date"]).any() and merged["date"].max() == pd.Timestamp("2026-07-19")


def test_merge_refuses_to_go_backwards_or_leave_a_gap(traffic, ports):
    old, new = extended(traffic, ports)
    with pytest.raises(SchemaError, match="older than"):
        portwatch.merge_refresh(old, new[new["date"] < "2026-07-01"])
    with pytest.raises(SchemaError, match="gap"):
        portwatch.merge_refresh(old, new[new["date"] > "2026-07-15"])
    with pytest.raises(SchemaError, match="missing"):
        portwatch.merge_refresh(old, new[new["portname"] != "Suez Canal"])


def test_hub_csv_takes_over_when_the_query_service_fails(monkeypatch, tmp_path, traffic, ports):
    old, new = extended(traffic, ports)
    csv = pd.concat([old[old["date"] < "2026-06-10"], new]).assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False)
    monkeypatch.setattr(http.requests, "get", lambda url, **k: Response(None, text="\ufeff" + csv) if "hub" in url else Response({"error": {"code": 400}}))
    saved = {}
    monkeypatch.setattr(portwatch, "save_traffic", lambda df, name, url, extra: saved.update(df=df, name=name) or {"source": name} | extra)
    info = portwatch.refresh(cache_dir=tmp_path)
    assert info["source"] == "hub_csv" and info["routes_failed"] and saved["df"]["date"].max() == pd.Timestamp("2026-07-19")


def test_validation_catches_bad_tables(traffic, ports):
    good = eight(traffic, ports)
    assert validate(good).ok
    assert not validate(pd.concat([good, good.tail(1)])).ok
    assert not validate(good.assign(n_total=-1)).ok
    assert not validate(good.assign(portid=good["portid"].replace("chokepoint6", "chokepoint60"))).ok


# ---- Open-Meteo
def test_weather_reduces_hours_to_days_and_skips_waves_for_canals(monkeypatch, tmp_path):
    seen = []
    def get(url, params=None, **k):
        seen.append(url)
        return Response(weather_body(gust=70, wave=3))
    monkeypatch.setattr(http.requests, "get", get)
    days, status, _, ev = open_meteo.daily_outlook(HORMUZ, cache_dir=tmp_path)
    assert status == "ok" and len(days) == 8 and days[0]["wave_height_m"] == 3 and days[0]["wind_gust_kmh"] == 70 and len(ev) == 8
    seen.clear()
    days, status, *_ = open_meteo.daily_outlook(PANAMA, cache_dir=tmp_path)
    assert status == "ok" and "wave_height_m" not in days[0] and not any("marine" in u for u in seen)


def test_weather_without_waves_is_marked_partial(monkeypatch, tmp_path):

    monkeypatch.setattr(http.requests, "get", router({"marine-api.open-meteo.com": requests.Timeout("x")}))
    days, status, detail, _ = open_meteo.daily_outlook(HORMUZ, cache_dir=tmp_path)
    assert status == "stale" and "marine unavailable" in detail and "wave_height_m" not in days[0]


# ---- GDACS
def test_gdacs_keeps_only_events_inside_the_radius(monkeypatch, tmp_path):
    feats = [gdacs_feature(26.5, 57.0, eventid=1), gdacs_feature(50.0, 10.0, eventid=2), gdacs_feature(26.3, 56.9, "Green", eventid=3)]
    monkeypatch.setattr(http.requests, "get", router({"gdacs.org": Response({"features": feats})}))
    ev, status, _ = gdacs.alerts(HORMUZ, NOW.date(), cache_dir=tmp_path)
    assert [e.severity for e in ev] == ["Orange", "Green"] and ev[0].impact > ev[1].impact and ev[0].event_end is None
    assert all(e.url.startswith("https://www.gdacs.org") and e.distance_km < 400 for e in ev) and status == "ok"


# ---- GDELT
def test_news_is_deduplicated_and_must_name_the_route(monkeypatch, tmp_path):
    arts = [article("Tanker attacked near Strait of Hormuz, officials say", "a.com"),
            article("Tanker attacked near Strait of Hormuz, officials say", "b.com", path="b"),
            article("Tanker attacked near Strait of Hormuz officials say", "c.com", path="c"),
            article("Port strike delays cargo in Rotterdam", "d.com"), article("Hormuz restaurant wins award", "e.com")]
    monkeypatch.setattr(http.requests, "get", router({"gdeltproject.org": Response({"articles": arts})}))
    ev, levels, *_ = gdelt.headlines(HORMUZ, NOW, cache_dir=tmp_path)
    assert len(ev) == 1 and ev[0].verification_status == "corroborated" and "3 domains" in ev[0].summary
    assert 0 < levels["security"] <= 65 and levels["operations"] == 0


def test_single_source_news_is_capped_low_and_easing_counts_less(monkeypatch, tmp_path):
    many = [article(f"Strait of Hormuz attack number {w}", "one.com", path=w) for w in
            "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()]
    monkeypatch.setattr(http.requests, "get", router({"gdeltproject.org": Response({"articles": many})}))
    _, levels, *_ = gdelt.headlines(HORMUZ, NOW, cache_dir=tmp_path / "1")
    assert levels["security"] <= 35
    worse = gdelt.classify("Panama Canal closed after collision", PANAMA)
    better = gdelt.classify("Panama Canal resumes traffic after collision", PANAMA)
    assert not worse[3] and better[3]


# ---- notices
def test_position_parsing():
    assert operational_notices.parse_positions("AREA 12-34.5N 043-21.0E AND 34-30S 018-15W")[0] == pytest.approx((12.575, 43.35))
    assert operational_notices.parse_positions("34-30S 018-15W")[0] == pytest.approx((-34.5, -18.25))
    assert operational_notices.nga_time("081653Z MAY 2024") == "2024-05-08T16:53:00+00:00" and operational_notices.nga_time("soon") is None


def test_notices_combine_sources_and_survive_one_outage(monkeypatch, tmp_path):
    warn = Response({"broadcast-warn": [nga_warning("GUNNERY EXERCISE IN AREA 26-20N 056-40E.", 7), nga_warning("BUOY UNLIT 26-20N 056-40E.", 8)]})
    monkeypatch.setattr(http.requests, "get", router({"msi.nga.mil": warn}))
    ev, status, _ = operational_notices.notices(HORMUZ, NOW.date(), cache_dir=tmp_path / "a")
    assert status == "ok" and sorted(e.source_name for e in ev) == ["NGA Maritime Safety Information", "U.S. MARAD"]
    monkeypatch.setattr(http.requests, "get", router({"msi.nga.mil": requests.Timeout("x")}))
    ev, status, note = operational_notices.notices(HORMUZ, NOW.date(), cache_dir=tmp_path / "b")
    assert status == "stale" and "NGA unavailable" in note and len(ev) == 1


def test_manual_notice_is_ignored_before_it_was_published(monkeypatch, tmp_path):
    f = tmp_path / "n.yaml"
    f.write_text("notices:\n- {portname: Panama Canal, source: ACP, title: T, url: 'https://pancanal.com/x', type: draft_limit, "
                 "published_at: 2026-06-10, effective_from: 2026-06-20}\n")
    monkeypatch.setattr(operational_notices, "MANUAL_NOTICES", f)
    assert operational_notices.manual(PANAMA, pd.Timestamp("2026-06-05").date()) == []
    got = operational_notices.manual(PANAMA, pd.Timestamp("2026-06-12").date())
    assert got[0].published_at == "2026-06-10" and got[0].event_start == "2026-06-20" and np.isclose(got[0].impact, 60)
