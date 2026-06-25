"""Contracts for persisted promotion-gate reports."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict


class GateDecision(str, Enum):
    REJECT = "REJECT"
    TIE_KEEP_CHAMPION = "TIE_KEEP_CHAMPION"
    PROMOTION_ELIGIBLE = "PROMOTION_ELIGIBLE"


class EvaluationMetrics(BaseModel):
    """Confusion-matrix metrics at the serving threshold."""

    model_config = ConfigDict(extra="allow")

    tp: int
    fp: int
    tn: int
    fn: int
    fpr: float
    recall: float


class HoldoutEvaluation(BaseModel):
    """Champion and challenger results on the reference holdout."""

    rows: int
    positives: int
    negatives: int
    champion: dict[str, Any]
    challenger: dict[str, Any]


class EvaluationRecipe(BaseModel):
    """How the gate holdout was selected."""

    evaluation_data: str
    holdout_selection: str
    split_policy: dict[str, Any]


class FeedbackQualityPanel(BaseModel):
    """Small feedback summary included with the gate decision."""

    status: str
    reason: str
    audit_recommended: bool
    coverage: float
    unclear_rate: float


class GateReport(BaseModel):
    """Persisted promotion-gate report."""

    candidate_version: str
    champion_version: str
    decision: GateDecision
    reasons: list[str]
    threshold: float
    fraud_catch_lift: int
    evaluation_recipe: EvaluationRecipe
    holdout_evaluation: HoldoutEvaluation
    feedback_quality_panel: FeedbackQualityPanel
    generated_at: str
