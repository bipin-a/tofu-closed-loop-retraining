"""Candidate training tests for feedback-derived rows."""

import json

import pandas as pd

import train_candidate
from closed_loop_retraining import config, model_store, splits


def test_train_candidate_appends_only_eligible_new_feedback_rows(tmp_path, monkeypatch):
    paths, base, refresh = _arrange_training_run(tmp_path, monkeypatch)
    monkeypatch.setattr(train_candidate.feedback, "MIN_USABLE_FEEDBACK_ROWS", 2)

    result = train_candidate.train_candidate(
        "test_challenger",
        base_data=paths["base"],
        refresh_data=paths["refresh"],
    )

    manifest = model_store.read_manifest(
        paths["candidates_dir"] / result["version"] / "manifest.json"
    )
    expected_snapshot_rows = len(base) + len(splits.split_train_holdout(refresh)[0]) + 2

    assert result["snapshot_rows"] == expected_snapshot_rows
    assert result["feedback_added_to_training"] is True
    assert manifest.training_snapshot.feedback_rows_added == 2
    assert manifest.feedback_training.feedback_added_to_training is True
    assert f"{paths['feedback']}:eligible_feedback" in manifest.training_snapshot.sources


def test_train_with_warnings_appends_feedback_even_when_quality_flags_fire(
    tmp_path,
    monkeypatch,
):
    paths, base, refresh = _arrange_training_run(
        tmp_path,
        monkeypatch,
        predictions_factory=_suspicious_predictions,
        feedback_factory=_suspicious_feedback,
    )
    monkeypatch.setattr(train_candidate.feedback, "MIN_USABLE_FEEDBACK_ROWS", 2)

    result = train_candidate.train_candidate(
        "warnings",
        base_data=paths["base"],
        refresh_data=paths["refresh"],
        feedback_policy=train_candidate.FeedbackPolicy.TRAIN_WITH_WARNINGS.value,
    )

    manifest = model_store.read_manifest(
        paths["candidates_dir"] / result["version"] / "manifest.json"
    )
    expected_snapshot_rows = len(base) + len(splits.split_train_holdout(refresh)[0]) + 3

    assert result["snapshot_rows"] == expected_snapshot_rows
    assert result["feedback_added_to_training"] is True
    assert result["feedback_status"] == "trained_with_feedback_warnings"
    assert manifest.training_snapshot.feedback_rows_added == 3
    assert manifest.feedback_training.audit_recommended is True


def test_strict_policy_withholds_feedback_when_quality_flags_fire(tmp_path, monkeypatch):
    paths, base, refresh = _arrange_training_run(
        tmp_path,
        monkeypatch,
        predictions_factory=_suspicious_predictions,
        feedback_factory=_suspicious_feedback,
    )
    monkeypatch.setattr(train_candidate.feedback, "MIN_USABLE_FEEDBACK_ROWS", 2)

    result = train_candidate.train_candidate(
        "strict",
        base_data=paths["base"],
        refresh_data=paths["refresh"],
        feedback_policy=train_candidate.FeedbackPolicy.STRICT.value,
    )

    manifest = model_store.read_manifest(
        paths["candidates_dir"] / result["version"] / "manifest.json"
    )
    expected_snapshot_rows = len(base) + len(splits.split_train_holdout(refresh)[0])

    assert result["snapshot_rows"] == expected_snapshot_rows
    assert result["feedback_added_to_training"] is False
    assert result["feedback_status"] == "withheld_for_audit"
    assert manifest.training_snapshot.feedback_rows_added == 0


def test_train_with_warnings_excludes_holdout_but_not_training_snapshot():
    refresh = _applications(range(20, 60))
    refresh_train, refresh_holdout = splits.split_train_holdout(refresh)
    base = _applications(range(0, 20))
    snapshot = splits.build_training_snapshot(base, refresh_train)

    strict_exclusions = train_candidate.feedback_exclusion_rows(
        train_candidate.FeedbackPolicy.STRICT,
        snapshot=snapshot,
        refresh_holdout=refresh_holdout,
    )
    warning_exclusions = train_candidate.feedback_exclusion_rows(
        train_candidate.FeedbackPolicy.TRAIN_WITH_WARNINGS,
        snapshot=snapshot,
        refresh_holdout=refresh_holdout,
    )

    assert len(strict_exclusions) == len(snapshot) + len(refresh_holdout)
    assert len(warning_exclusions) == len(refresh_holdout)
    assert warning_exclusions[config.FEATURES + [config.LABEL]].equals(
        refresh_holdout[config.FEATURES + [config.LABEL]]
    )


def test_train_candidate_can_disable_feedback_dataset(tmp_path, monkeypatch):
    base = _applications(range(0, 20))
    refresh = _applications(range(20, 60))

    base_path = tmp_path / "applications_v1.csv"
    refresh_path = tmp_path / "applications_v2.csv"
    registry_path = tmp_path / "registry.json"
    candidates_dir = tmp_path / "models" / "candidates"

    base.to_csv(base_path, index=False)
    refresh.to_csv(refresh_path, index=False)
    _write_empty_registry(registry_path)

    monkeypatch.setattr(config, "PREDICTIONS", tmp_path / "missing_predictions.csv")
    monkeypatch.setattr(config, "FEEDBACK", tmp_path / "missing_feedback.csv")
    monkeypatch.setattr(config, "REGISTRY_PATH", registry_path)
    monkeypatch.setattr(config, "CANDIDATES_DIR", candidates_dir)

    result = train_candidate.train_candidate(
        "no_feedback",
        base_data=base_path,
        refresh_data=refresh_path,
        feedback_policy=train_candidate.FeedbackPolicy.DISABLED.value,
    )

    manifest = model_store.read_manifest(
        candidates_dir / result["version"] / "manifest.json"
    )
    expected_snapshot_rows = len(base) + len(splits.split_train_holdout(refresh)[0])

    assert result["snapshot_rows"] == expected_snapshot_rows
    assert result["feedback_added_to_training"] is False
    assert result["feedback_status"] == "disabled"
    assert manifest.training_snapshot.feedback_rows_added == 0
    assert manifest.feedback_training.status == "disabled"
    assert manifest.training_snapshot.sources == [
        str(base_path),
        f"{refresh_path}:train",
    ]


def _passing_predictions(refresh_holdout: pd.DataFrame) -> pd.DataFrame:
    holdout_features = refresh_holdout.iloc[0][config.FEATURES].to_dict()
    rows = [
        _prediction_row("new_fraud", _features(101), score=0.82, decision=1),
        _prediction_row("new_legit", _features(102), score=0.28, decision=0),
        _prediction_row("unclear", _features(103), score=0.76, decision=1),
        _prediction_row("holdout_overlap", holdout_features, score=0.91, decision=1),
    ]
    return pd.DataFrame(rows)


def _suspicious_predictions(refresh_holdout: pd.DataFrame) -> pd.DataFrame:
    rows = [
        _prediction_row("low_score_fraud_1", _features(201), score=0.01, decision=0),
        _prediction_row("low_score_fraud_2", _features(202), score=0.02, decision=0),
        _prediction_row("low_score_fraud_3", _features(203), score=0.03, decision=0),
    ]
    return pd.DataFrame(rows)


def _passing_feedback() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "prediction_id": "new_fraud",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
            {
                "prediction_id": "new_legit",
                "feedback_timestamp": "2025-10-01",
                "verdict": "legit",
            },
            {
                "prediction_id": "unclear",
                "feedback_timestamp": "2025-10-01",
                "verdict": "unclear",
            },
            {
                "prediction_id": "holdout_overlap",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
        ]
    )


def _suspicious_feedback() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "prediction_id": "low_score_fraud_1",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
            {
                "prediction_id": "low_score_fraud_2",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
            {
                "prediction_id": "low_score_fraud_3",
                "feedback_timestamp": "2025-10-01",
                "verdict": "fraud",
            },
        ]
    )


def _arrange_training_run(
    tmp_path,
    monkeypatch,
    predictions_factory=_passing_predictions,
    feedback_factory=_passing_feedback,
):
    base = _applications(range(0, 20))
    refresh = _applications(range(20, 60))
    _, refresh_holdout = splits.split_train_holdout(refresh)

    paths = {
        "base": tmp_path / "applications_v1.csv",
        "refresh": tmp_path / "applications_v2.csv",
        "predictions": tmp_path / "predictions.csv",
        "feedback": tmp_path / "feedback.csv",
        "registry": tmp_path / "registry.json",
        "candidates_dir": tmp_path / "models" / "candidates",
    }

    base.to_csv(paths["base"], index=False)
    refresh.to_csv(paths["refresh"], index=False)
    predictions_factory(refresh_holdout).to_csv(paths["predictions"], index=False)
    feedback_factory().to_csv(paths["feedback"], index=False)
    _write_empty_registry(paths["registry"])

    monkeypatch.setattr(config, "PREDICTIONS", paths["predictions"])
    monkeypatch.setattr(config, "FEEDBACK", paths["feedback"])
    monkeypatch.setattr(config, "REGISTRY_PATH", paths["registry"])
    monkeypatch.setattr(config, "CANDIDATES_DIR", paths["candidates_dir"])
    return paths, base, refresh


def _write_empty_registry(path):
    path.write_text(
        json.dumps(
            {
                "active": {
                    "version": "v1",
                    "artifact_path": "models/model.pkl",
                    "threshold": 0.5,
                },
                "candidates": [],
            }
        ),
        encoding="utf-8",
    )


def _applications(indexes: range) -> pd.DataFrame:
    return pd.DataFrame(
        [{**_features(index), config.LABEL: index % 2} for index in indexes]
    )


def _prediction_row(
    prediction_id: str,
    features: dict,
    score: float,
    decision: int,
) -> dict:
    return {
        "prediction_id": prediction_id,
        "timestamp": "2025-09-01T00:00:00",
        "model_version": "v1",
        **features,
        "score": score,
        "decision": decision,
    }


def _features(index: int) -> dict:
    return {
        "application_completion_seconds": float(500 + index),
        "hour_of_day": index % 24,
        "email_domain_risk_score": round(0.005 * index, 3),
        "account_age_days": 100 + index,
        "num_applications_last_24h": index % 4,
        "ip_location_mismatch_km": float(20 + index),
        "is_vpn_or_proxy": index % 2,
        "profile_trust_score": round(0.95 - (0.001 * index), 3),
    }
