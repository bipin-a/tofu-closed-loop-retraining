"""Serving uses the threshold from the active registry pointer."""

import numpy as np

import predict


def test_score_uses_active_registry_threshold(monkeypatch):
    monkeypatch.setattr(
        predict,
        "load_active_model",
        lambda: (_FixedScoreModel(0.7), "candidate_x", 0.8),
    )

    result = predict.score(_application())

    assert result == {
        "model_version": "candidate_x",
        "score": 0.7,
        "threshold": 0.8,
        "decision": "allow",
    }


class _FixedScoreModel:
    def __init__(self, score: float):
        self.score = score

    def predict_proba(self, _):
        return np.array([[1 - self.score, self.score]])


def _application() -> dict:
    return {
        "application_completion_seconds": 45.0,
        "hour_of_day": 3,
        "email_domain_risk_score": 0.7,
        "account_age_days": 4,
        "num_applications_last_24h": 9,
        "ip_location_mismatch_km": 3200.0,
        "is_vpn_or_proxy": 1,
        "profile_trust_score": 0.2,
    }
