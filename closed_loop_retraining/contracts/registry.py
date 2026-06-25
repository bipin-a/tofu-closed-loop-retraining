"""Contracts for registry.json."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CandidateStatus(str, Enum):
    CANDIDATE = "candidate"
    REJECTED = "rejected"
    TIE_KEEP_CHAMPION = "tie_keep_champion"
    PROMOTION_ELIGIBLE = "promotion_eligible"
    ACTIVE = "active"


class ActiveModelPointer(BaseModel):
    """Registry pointer to the model currently used for serving."""

    model_config = ConfigDict(extra="allow")

    version: str
    artifact_path: str
    threshold: float = 0.5
    manifest_path: str | None = None
    gate_report_path: str | None = None
    rollback_to: dict[str, Any] | None = None


class CandidateEntry(BaseModel):
    """Small registry record for a challenger moving through the gate."""

    version: str
    status: CandidateStatus
    manifest_path: str
    gate_report_path: str | None = None
    created_at: str | None = None


class Registry(BaseModel):
    """Top-level registry.json contract."""

    active: ActiveModelPointer
    candidates: list[CandidateEntry] = Field(default_factory=list)
