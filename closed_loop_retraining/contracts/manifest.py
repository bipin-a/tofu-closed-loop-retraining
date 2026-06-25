"""Contracts for candidate manifest.json files."""

from typing import Any

from pydantic import BaseModel


class TrainingSnapshot(BaseModel):
    """Training data summary written into a candidate manifest."""

    sources: list[str]
    excluded_evaluation_rows: str
    rows: int
    feedback_rows_added: int


class FeedbackTrainingDecision(BaseModel):
    """Why feedback was or was not allowed into the training snapshot."""

    feedback_training_used: bool
    feedback_quality_verdict: str
    withheld_stream: str | None = None
    feedback_withheld_reason: str
    audit_recommended: bool
    merge_policy_for_passing_streams: list[str]


class CandidateManifest(BaseModel):
    """Metadata stored next to a trained candidate artifact."""

    version: str
    artifact_path: str
    artifact_format: str
    model_type: str
    hyperparameters: dict[str, Any]
    schema_version: str
    preprocessor_version: str
    preprocessor: str
    feature_list: list[str]
    threshold: float
    calibration: str
    training_snapshot: TrainingSnapshot
    split_policy: dict[str, Any]
    data_hash: str
    feedback_training: FeedbackTrainingDecision
    created_at: str
