"""Per-source status, so an outage is always visible and never read as 'no risk'."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

Status = Literal["ok", "stale", "unavailable", "not_configured", "not_fetched", "context_only"]


@dataclass
class SourceHealth:
    source: str
    status: Status
    checked_at: str
    detail: str = ""
    last_success: str | None = None
    records: int = 0

    def as_dict(self) -> dict:
        return asdict(self)
