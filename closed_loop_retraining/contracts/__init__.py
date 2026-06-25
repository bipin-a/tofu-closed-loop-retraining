"""Public contract exports for the local retraining workflow.

The concrete models live beside the JSON documents they validate: registry,
candidate manifests, and gate reports. This module keeps call sites readable by
supporting imports such as ``contracts.Registry``.
"""

from closed_loop_retraining.contracts.gate import (
    EvaluationMetrics,
    EvaluationRecipe,
    FeedbackQualityPanel,
    GateDecision,
    GateReport,
    HoldoutEvaluation,
)
from closed_loop_retraining.contracts.manifest import (
    CandidateManifest,
    FeedbackTrainingDecision,
    TrainingSnapshot,
)
from closed_loop_retraining.contracts.registry import (
    ActiveModelPointer,
    CandidateEntry,
    CandidateStatus,
    Registry,
)

__all__ = [
    "ActiveModelPointer",
    "CandidateEntry",
    "CandidateManifest",
    "CandidateStatus",
    "EvaluationRecipe",
    "EvaluationMetrics",
    "FeedbackQualityPanel",
    "FeedbackTrainingDecision",
    "GateDecision",
    "GateReport",
    "HoldoutEvaluation",
    "Registry",
    "TrainingSnapshot",
]
