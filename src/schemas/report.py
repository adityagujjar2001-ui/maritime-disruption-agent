"""What the language model is allowed to write. Tables, links and scores are added by Python afterwards."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(description="One or two plain sentences. No URLs. Copy numbers and dates exactly from the tools.")
    basis: Literal["evidence", "computed"] = Field(
        description="'evidence' for anything about the outside world; 'computed' only for the forecast or the risk index.")
    evidence_ids: list[str] = Field(default_factory=list, description="IDs from get_relevant_evidence. Required when basis is 'evidence'.")


class RouteImpact(Claim):
    effect: Literal["direct", "plausible_indirect"] = Field(description="Direct effect on this waterway, or only a plausible knock-on.")


class SituationReport(BaseModel):
    executive_assessment: list[Claim] = Field(description="Two to four claims: index, band, peak date, how complete the evidence is.")
    traffic_outlook: list[Claim] = Field(description="Expected container-vessel counts compared with normal.")
    risk_drivers: list[Claim] = Field(description="Main drivers, largest contribution first.")
    route_impact: list[RouteImpact] = Field(default_factory=list, description="Why the evidence could affect this route.")
    conflicting_or_weak_evidence: list[Claim] = Field(default_factory=list)
    watchlist: list[str] = Field(description="Three to five specific things to check next. No numbers.")
    limitations: list[str] = Field(default_factory=list, description="Extra limits beyond the standard disclaimer. No numbers.")
