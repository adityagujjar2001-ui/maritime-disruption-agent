"""Keeps the latest evidence bundle per chokepoint, so page reruns never call an API."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from config.settings import DATA_CACHE, get_chokepoint

FOLDER = DATA_CACHE / "bundles"


def save(bundle: dict) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / f"{bundle['chokepoint']['portid']}.json").write_text(json.dumps(bundle), encoding="utf-8")


def load(portname: str, latest_observation: str) -> dict | None:
    """None when nothing was fetched today, or when the traffic data has changed since."""
    path = FOLDER / f"{get_chokepoint(portname)['portid']}.json"
    if not path.exists():
        return None
    b = json.loads(path.read_text(encoding="utf-8"))
    same_day = b["generated_at"][:10] == datetime.now(timezone.utc).date().isoformat()
    return b if same_day and b["forecast"]["last_observation"] == latest_observation else None
