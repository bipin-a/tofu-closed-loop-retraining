"""Shared settings for the local closed-loop retraining slice.

This file is intentionally small and explicit. It centralizes paths, feature
schema, serving policy, split policy, and the training recipe so those choices
are easy to review before reading the workflow scripts.
"""

from pathlib import Path

# Paths
#
# config.py lives in closed_loop_retraining/, so the project root is one level
# above the package directory.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CANDIDATES_DIR = MODELS_DIR / "candidates"
REGISTRY_PATH = ROOT / "registry.json"

APPLICATIONS_V1 = DATA_DIR / "applications_v1.csv"
APPLICATIONS_V2 = DATA_DIR / "applications_v2.csv"
PREDICTIONS = DATA_DIR / "predictions.csv"
FEEDBACK = DATA_DIR / "feedback.csv"

# Feature schema
#
# schema_version names the model-ready feature contract. preprocessor_version
# names the transform that produces it. The starter model consumes raw numeric
# CSV columns directly, so the local preprocessor is a no-op.
FEATURES = [
    "application_completion_seconds",
    "hour_of_day",
    "email_domain_risk_score",
    "account_age_days",
    "num_applications_last_24h",
    "ip_location_mismatch_km",
    "is_vpn_or_proxy",
    "profile_trust_score",
]
LABEL = "label"
SCHEMA_VERSION = "application_features_v1"
PREPROCESSOR_VERSION = "raw_features_v1"

# Serving policy
#
# Fixed for this local slice. Per-model threshold selection / recalibration is
# deliberately future work.
THRESHOLD = 0.5

# Split policy
#
# The synthetic CSVs carry no applicant, employer, device, campaign, source, or
# timestamp keys. A deterministic label-stratified random split is the honest
# local choice; production should use grouped or time-aware splits when those
# keys exist.
SPLIT_SEED = 42
HOLDOUT_FRACTION = 0.30
SPLIT_POLICY = {
    "method": "deterministic label-stratified random split",
    "seed": SPLIT_SEED,
    "holdout_fraction": HOLDOUT_FRACTION,
    "stratified_on": LABEL,
}

# Training recipe
#
# Reuse the champion's model family and hyperparameters for the challenger so
# the gate compares data freshness, not an unrelated model change.
MODEL_TYPE = "LogisticRegression"
HYPERPARAMETERS = {"max_iter": 1000}
TRAINING_RECIPE = {
    "model_type": MODEL_TYPE,
    "hyperparameters": HYPERPARAMETERS,
}
