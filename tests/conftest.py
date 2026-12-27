import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Tests never use your keys, your refreshed traffic data or your cache.
os.environ.update(LLM_PROVIDER="none", REPORT_MODE="agent", ACLED_EMAIL="", ACLED_PASSWORD="")

from config.settings import chokepoint_names  # noqa: E402
from src.data_sources import http, traffic_store  # noqa: E402
from src.data_sources.traffic_store import load_static  # noqa: E402
from src.features.traffic_features import to_wide  # noqa: E402

_SANDBOX = Path(tempfile.mkdtemp(prefix="mda-tests-"))
traffic_store.STORE, traffic_store.STORE_META = _SANDBOX / "traffic.parquet", _SANDBOX / "traffic_meta.json"
http.DATA_CACHE = _SANDBOX / "cache"


@pytest.fixture(scope="session")
def traffic():
    return load_static()[0]


@pytest.fixture(scope="session")
def ports():
    return chokepoint_names()


@pytest.fixture(scope="session")
def wide(traffic, ports):
    return to_wide(traffic, "n_container")[ports]
