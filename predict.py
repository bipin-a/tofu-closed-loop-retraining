"""Score an application with the active model and registry threshold.

Usage:
    python predict.py  # scores a sample row

In prod this is wrapped in a Flask endpoint that reads registry.json
on startup and loads the active model. Predictions get logged to
data/predictions.csv (see the prediction log).
"""

import pandas as pd

from closed_loop_retraining import config, model_store


def load_active_model():
    """Return (model, version, threshold) for the active registry pointer."""
    return model_store.load_active_model()


def score(application: dict) -> dict:
    model, version, threshold = load_active_model()
    X = pd.DataFrame([application])[config.FEATURES]
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "model_version": version,
        "score": proba,
        "threshold": threshold,
        "decision": "block" if proba >= threshold else "allow",
    }


if __name__ == "__main__":
    sample = {
        "application_completion_seconds": 45.0,
        "hour_of_day": 3,
        "email_domain_risk_score": 0.7,
        "account_age_days": 4,
        "num_applications_last_24h": 9,
        "ip_location_mismatch_km": 3200.0,
        "is_vpn_or_proxy": 1,
        "profile_trust_score": 0.2,
    }
    print(score(sample))
