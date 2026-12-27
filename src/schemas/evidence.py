"""The one shape every external record is turned into."""
from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SourceType = Literal["weather", "news", "conflict", "disaster", "operations", "economic"]


class Evidence(BaseModel):
    evidence_id: str
    source_name: str
    source_type: SourceType
    factor: Literal["weather", "security", "operations", "disaster", "economic"]
    title: str
    summary: str = ""
    url: str
    published_at: str | None = None       # when the source published or first saw it
    event_start: str | None = None        # when the thing itself happens
    event_end: str | None = None
    retrieved_at: str
    latitude: float | None = None
    longitude: float | None = None
    distance_km: float | None = None
    severity: str | None = None           # as the source states it
    event_type: str | None = None
    source_confidence: Literal["high", "medium", "low", "unknown"] = "unknown"
    verification_status: Literal["official", "corroborated", "reported", "unverified"] = "unverified"
    affected_chokepoints: list[str] = Field(default_factory=list)
    data_quality_flags: list[str] = Field(default_factory=list)
    impact: float = 0.0                   # 0-100, computed in Python from config/risk_weights.yaml

    @field_validator("url")
    @classmethod
    def _http_only(cls, v: str) -> str:
        if not v.startswith(("https://", "http://")):
            raise ValueError("evidence needs an http(s) source URL")
        return v


def make_id(prefix: str, *parts: str) -> str:
    """Stable across runs: the same record always gets the same ID."""
    return f"{prefix}-{hashlib.sha1('|'.join(parts).encode()).hexdigest()[:8]}"
