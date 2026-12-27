"""Every page must render with no network and no evidence fetched."""
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import ROOT
from src.services import bundle_store
from src.services import pipeline


@pytest.mark.parametrize("page", ["1_Overview", "2_Traffic_Forecast", "3_Risk_Evidence", "4_Situation_Report", "5_Model_and_Data_Health"])
def test_page_renders_offline(page, monkeypatch, tmp_path):
    monkeypatch.setattr(bundle_store, "FOLDER", tmp_path)
    anomaly_calls = []
    if page == "1_Overview":
        monkeypatch.setattr(pipeline, "anomaly_watch", lambda: anomaly_calls.append(True) or {})
    at = AppTest.from_file(str(ROOT / "pages" / f"{page}.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    if page == "1_Overview":
        assert not anomaly_calls
        assert any(b.label == "Calculate traffic anomaly watch" for b in at.button)
    if page == "4_Situation_Report":
        at.button[-1].click().run() if at.button[-1].label in ("Write report", "Build report") else next(
            b for b in at.button if b.label in ("Write report", "Build report")).click().run()
        assert not at.exception and any("situation report" in m.value for m in at.markdown)
    if page in ("1_Overview", "2_Traffic_Forecast"):
        assert any("days old" in w.value for w in at.warning)
