"""The forecast issued at D must not change when anything after D changes."""
import numpy as np
import pandas as pd
import pytest

from src.features.traffic_features import feature_names, horizon_frame, origin_features
from src.forecasting.baselines import sarimax_paths, simple_baselines
from src.forecasting.direct_horizon import DirectForecaster, ModelSpec, make_frames

D = pd.Timestamp("2024-03-10")


def corrupt_after(wide, day):
    w = wide.copy()
    w.loc[w.index > day] = 9999.0
    return w


@pytest.mark.parametrize("h", [1, 3, 7, 8, 14, 16])
def test_features_ignore_the_future(wide, ports, h):
    cols = feature_names(True, ports)
    a, b = horizon_frame(wide, h, ports), horizon_frame(corrupt_after(wide, D), h, ports)
    rows = a["origin"] <= D
    pd.testing.assert_frame_equal(a.loc[rows, cols], b.loc[rows, cols])


@pytest.mark.parametrize("h", [1, 7, 8, 16])
def test_labels_align_to_target_date(wide, ports, h):
    f = horizon_frame(wide, h, ports)
    row = f[(f["origin"] == D) & (f["portname"] == "Suez Canal")].iloc[0]
    assert row["target_date"] == D + pd.Timedelta(days=h)
    assert row["y"] == wide.loc[D + pd.Timedelta(days=h), "Suez Canal"]
    assert row["lag0"] == wide.loc[D, "Suez Canal"]


@pytest.mark.parametrize("h", range(1, 17))
def test_same_weekday_value_is_known_and_on_the_right_weekday(wide, ports, h):
    f = horizon_frame(wide, h, ports)
    row = f[(f["origin"] == D) & (f["portname"] == "Malacca Strait")].iloc[0]
    back = 7 * int(np.ceil(h / 7))
    source_day = D + pd.Timedelta(days=h - back)
    assert source_day <= D and source_day.dayofweek == row["target_date"].dayofweek
    assert row["sw1"] == wide.loc[source_day, "Malacca Strait"]


def test_one_step_features_equal_the_notebook_lags(wide):
    """Origin D lag0/1/2/6/13/27 and ma7 equal the notebook's lag1/2/3/7/14/28 and shifted ma7 for D+1."""
    s, f, t = wide["Panama Canal"], origin_features(wide), D + pd.Timedelta(days=1)
    for ours, theirs in zip((0, 1, 2, 6, 13, 27), (1, 2, 3, 7, 14, 28)):
        assert f[f"lag{ours}"].loc[D, "Panama Canal"] == s.shift(theirs).loc[t]
    assert f["ma7"].loc[D, "Panama Canal"] == pytest.approx(s.shift(1).rolling(7).mean().loc[t])


def test_model_fit_and_forecast_ignore_the_future(wide, ports):
    """Train at cutoff D and predict from D on clean and corrupted futures: identical output."""
    def run(w):
        frames = make_frames(w, [1, 7, 14], ports)
        m = DirectForecaster(ModelSpec(), ports, [1, 7, 14]).fit(frames, cutoff=D)
        return np.concatenate([m.predict(frames[h][frames[h]["origin"] == D], h) for h in (1, 7, 14)])
    np.testing.assert_array_equal(run(wide), run(corrupt_after(wide, D)))


def test_baselines_ignore_the_future(wide):
    a, b = (simple_baselines(w, range(1, 17)) for w in (wide, corrupt_after(wide, D)))
    for name in a:
        for h in a[name]:
            pd.testing.assert_series_equal(a[name][h].loc[D], b[name][h].loc[D])


def test_sarimax_filter_ignores_the_future(wide):
    s = wide["Suez Canal"].loc["2022-01-01":"2024-06-30"]
    bad = s.copy()
    bad[bad.index > D] = 500.0
    train = s[:D]
    i = s.index.get_loc(D)
    a = sarimax_paths(train, s, range(1, 8))[i]
    b = sarimax_paths(train, bad, range(1, 8))[i]
    np.testing.assert_allclose(a, b)
