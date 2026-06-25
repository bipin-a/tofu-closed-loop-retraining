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

    feedback_added_to_training: bool
    status: str
    reason: str
    audit_recommended: bool


class CandidateManifest(BaseModel):
    """Metadata stored next to a trained candidate artifact."""

    version: str
    artifact_path: str
    model_type: str
    hyperparameters: dict[str, Any]
    schema_version: str
    preprocessor_version: str
    feature_list: list[str]
    threshold: float
    threshold_policy: str
    training_snapshot: TrainingSnapshot
    split_policy: dict[str, Any]
    data_hash: str
    feedback_training: FeedbackTrainingDecision
    created_at: str
