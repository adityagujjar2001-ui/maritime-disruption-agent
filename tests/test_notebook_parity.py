"""The extracted anomaly layer must still give the numbers printed in the reference notebook."""
import pandas as pd
import pytest

from src.data_sources.events import load_events
from src.forecasting.anomaly import channel_scores

PRINTED_TAIWAN = {"2026-07-08": 0.219511, "2026-07-09": 0.374904, "2026-07-10": 0.716156, "2026-07-11": 0.653697, "2026-07-12": 0.762654}
PRINTED_LAST_DAY = {"Malacca Strait": 0.3388, "Cape of Good Hope": 0.2489, "Strait of Hormuz": 0.2034, "Panama Canal": 0.1876,
                    "Gibraltar Strait": 0.1635, "Bab el-Mandeb Strait": 0.1312, "Suez Canal": 0.1207}


def test_scores_match_the_notebook(traffic, ports):
    s = channel_scores(traffic, load_events(), ports).set_index(["portname", "date"])["system_score"]
    assert len(s) == 19080
    for day, v in PRINTED_TAIWAN.items():
        assert s["Taiwan Strait", pd.Timestamp(day)] == pytest.approx(v, abs=0.005)
    for port, v in PRINTED_LAST_DAY.items():                     # small drift comes from a newer XGBoost version
        assert s[port, pd.Timestamp("2026-07-12")] == pytest.approx(v, abs=0.01)
