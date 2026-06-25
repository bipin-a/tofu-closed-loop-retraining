"""Feedback-panel tests on the real prediction log + feedback file.

The defense: the system does not ignore feedback and does not blindly trust it.
It monitors unclear labels and production-visible quality flags before allowing
feedback-derived labels into training.
"""

import pandas as pd

from closed_loop_retraining import config, feedback


def _load():
    return pd.read_csv(config.PREDICTIONS), pd.read_csv(config.FEEDBACK)


def test_volume_passes_but_suspicious_fraud_stream_is_withheld():
    predictions, fb = _load()
    panel = feedback.summarize_feedback_quality(predictions, fb)

    # Enough usable rows to inspect the loop...
    assert panel["signals"]["volume_ready"] is True
    assert panel["signals"]["usable_feedback_rows"] >= feedback.MIN_USABLE_FEEDBACK_ROWS
    # ...but production-visible quality flags route the stream to audit before
    # it can train the model. Volume is not quality.
    assert panel["fraud_stream"]["needs_audit"] is True
    assert panel["fraud_stream"]["training_eligible"] is False
    assert panel["fraud_stream"]["audit_recommended"] is True
    assert panel["signals"]["feedback_eligible_for_training"] is False
    assert panel["signals"]["quality_flags"]


def test_join_drops_unclear_and_maps_labels():
    predictions, fb = _load()
    usable, n_unclear = feedback.join_feedback(predictions, fb)
    assert n_unclear > 0
    assert set(usable["verdict"].unique()) <= {"fraud", "legit"}
    assert (usable.loc[usable["verdict"] == "fraud", "feedback_label"] == 1).all()
    assert (usable.loc[usable["verdict"] == "legit", "feedback_label"] == 0).all()


def test_feedback_training_rows_exclude_unclear_and_holdout_matches():
    prediction_rows = [
        _prediction_row("pred_1", 1, score=0.81, decision=1),
        _prediction_row("pred_2", 2, score=0.22, decision=0),
        _prediction_row("pred_3", 3, score=0.75, decision=1),
        _prediction_row("pred_holdout", 4, score=0.91, decision=1),
    ]
    predictions = pd.DataFrame(prediction_rows)
    fb = pd.DataFrame(
        [
            {"prediction_id": "pred_1", "feedback_timestamp": "2025-10-01", "verdict": "fraud"},
            {"prediction_id": "pred_2", "feedback_timestamp": "2025-10-01", "verdict": "legit"},
            {"prediction_id": "pred_3", "feedback_timestamp": "2025-10-01", "verdict": "unclear"},
            {
                "prediction_id": "pred_holdout",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
        ]
    )
    holdout = pd.DataFrame([{**_features(4), config.LABEL: 1}])

    rows = feedback.build_feedback_training_rows(
        predictions=predictions,
        feedback=fb,
        feature_columns=config.FEATURES,
        label_column=config.LABEL,
        rows_to_exclude=holdout,
    )

    assert len(rows) == 2
    assert rows[config.LABEL].tolist() == [1, 0]
    assert not rows[config.FEATURES].eq(pd.Series(_features(4))).all(axis=1).any()


def test_quality_flags_use_only_prediction_and_feedback_signals():
    predictions, fb = _load()
    panel = feedback.summarize_feedback_quality(predictions, fb)

    assert panel["signals"]["positive_rate_ratio"] >= feedback.POSITIVE_RATE_RATIO_SUSPICIOUS
    assert "feedback_fraud_rate_high_vs_model_block_rate" in panel["signals"]["quality_flags"]
    assert panel["signals"]["low_score_fraud_count"] > 0
    assert "fraud_feedback_on_very_low_model_scores" in panel["signals"]["quality_flags"]
    assert "proven wrong" in panel["note"]


def _prediction_row(prediction_id: str, index: int, score: float, decision: int) -> dict:
    return {
        "prediction_id": prediction_id,
        "timestamp": "2025-09-01T00:00:00",
        "model_version": "v1",
        **_features(index),
        "score": score,
        "decision": decision,
    }


def _features(index: int) -> dict:
    return {
        "application_completion_seconds": float(300 + index),
        "hour_of_day": index % 24,
        "email_domain_risk_score": round(0.01 * index, 3),
        "account_age_days": 100 + index,
        "num_applications_last_24h": index % 5,
        "ip_location_mismatch_km": float(10 + index),
        "is_vpn_or_proxy": index % 2,
        "profile_trust_score": round(0.99 - (0.01 * index), 3),
    }
