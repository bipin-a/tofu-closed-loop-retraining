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


def test_quality_flags_use_only_prediction_and_feedback_signals():
    predictions, fb = _load()
    panel = feedback.summarize_feedback_quality(predictions, fb)

    assert panel["signals"]["positive_rate_ratio"] >= feedback.POSITIVE_RATE_RATIO_SUSPICIOUS
    assert "feedback_fraud_rate_high_vs_model_block_rate" in panel["signals"]["quality_flags"]
    assert panel["signals"]["low_score_fraud_count"] > 0
    assert "fraud_feedback_on_very_low_model_scores" in panel["signals"]["quality_flags"]
    assert "proven wrong" in panel["note"]
