"""Shared configuration for the closed-loop retraining slice.

One place for the feature contract, the fixed serving policy, and the split
parameters so they are not duplicated across scripts or hidden in serving code.
"""

from pathlib import Path

# Repo layout. config.py lives in closed_loop_retraining/, so the project root is one
# level above the package directory.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
CANDIDATES_DIR = MODELS_DIR / "candidates"
REGISTRY_PATH = ROOT / "registry.json"

APPLICATIONS_V1 = DATA_DIR / "applications_v1.csv"
APPLICATIONS_V2 = DATA_DIR / "applications_v2.csv"
PREDICTIONS = DATA_DIR / "predictions.csv"
FEEDBACK = DATA_DIR / "feedback.csv"

# Model-ready feature contract. schema_version names this contract;
# preprocessor_version names the transform that produces it (a no-op here,
# because the starter model consumes raw numeric CSV columns directly).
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

# Fixed serving policy for v1. Stored in bundle metadata and read by the gate
# and predict.py, rather than hardcoded in serving code. Per-model threshold
# selection / recalibration is deliberately future work.
THRESHOLD = 0.5

# Deterministic split policy. The synthetic CSVs carry no applicant, employer,
# device, campaign, source, or timestamp keys, so a label-stratified random
# split is the honest local choice; production needs grouped/time-aware splits.
SPLIT_SEED = 42
HOLDOUT_FRACTION = 0.30

# Champion training recipe, reused for the challenger so the comparison is fair.
MODEL_TYPE = "LogisticRegression"
HYPERPARAMETERS = {"max_iter": 1000}
