import pandas as pd
import pytest

from src.features.normal import normal_for, normal_level
from src.forecasting.predictor import forecast_7_days


@pytest.mark.parametrize("lag", [1, 2, 5, 8, 9])
def test_live_window_is_the_next_seven_calendar_days(traffic, lag):
    last = traffic["date"].max()
    f = forecast_7_days(traffic, "Suez Canal", last + pd.Timedelta(days=lag))
    assert f["window_mode"] == "live" and len(f["days"]) == 7 and len(f["bridge_days"]) == lag
    assert [d["date"] for d in f["days"]] == [str((last + pd.Timedelta(days=lag + i)).date()) for i in range(1, 8)]
    assert all(d["low80"] <= d["predicted"] <= d["high80"] for d in f["days"])


def test_old_data_is_never_presented_as_the_coming_week(traffic):
    f = forecast_7_days(traffic, "Suez Canal", pd.Timestamp("2026-12-20"))
    assert f["window_mode"] == "historical" and f["data_age_days"] == 161 and f["days"][0]["date"] == "2026-07-13"


def test_every_chokepoint_gives_seven_days(traffic, ports):
    for p in ports:
        assert len(forecast_7_days(traffic, p, pd.Timestamp("2026-07-14"))["days"]) == 7


def test_forecast_from_an_earlier_origin_ignores_later_rows(traffic):
    o = pd.Timestamp("2026-05-01")
    full = forecast_7_days(traffic, "Malacca Strait", o, origin=o)
    cut = forecast_7_days(traffic[traffic["date"] <= o], "Malacca Strait", o, origin=o)
    assert full["days"] == cut["days"] and full["structural_reference"] == cut["structural_reference"]


def test_normal_uses_only_the_past(wide):
    o = pd.Timestamp("2025-03-01")
    days = pd.date_range("2025-03-02", periods=7)
    w = wide.copy()
    w.loc[w.index > o] = 0
    assert list(normal_for(wide, o, days, "Suez Canal")) == list(normal_for(w, o, days, "Suez Canal"))
    assert normal_level(wide).loc[o, "Suez Canal"] == normal_level(w).loc[o, "Suez Canal"]
