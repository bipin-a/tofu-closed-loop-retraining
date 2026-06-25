"""Activation only moves the pointer for gate-approved candidates."""

import pytest

from closed_loop_retraining import activation, contracts


def test_activate_moves_pointer_and_records_rollback():
    registry = activation.activate_in_registry(
        _registry(),
        "challenger_x",
        threshold=0.42,
        manifest_path="models/candidates/challenger_x/manifest.json",
        gate_report_path="models/candidates/challenger_x/gate_report.json",
        now="2026-06-25T00:00:00+00:00",
    )

    assert registry.active.version == "challenger_x"
    assert registry.active.artifact_path == "models/candidates/challenger_x/model.joblib"
    assert registry.active.threshold == 0.42
    assert registry.active.manifest_path == "models/candidates/challenger_x/manifest.json"
    assert registry.active.gate_report_path == "models/candidates/challenger_x/gate_report.json"
    assert registry.active.rollback_to["version"] == "v1"
    assert registry.candidates[0].status == contracts.CandidateStatus.ACTIVE


def test_refuse_to_activate_non_eligible_candidate():
    registry = _registry()
    registry.candidates[0].status = contracts.CandidateStatus.TIE_KEEP_CHAMPION

    with pytest.raises(ValueError, match="promotion_eligible"):
        activation.activate_in_registry(
            registry,
            "challenger_x",
            threshold=0.5,
            manifest_path="m",
            gate_report_path="g",
            now="t",
        )


def test_refuse_to_activate_candidate_without_gate_report():
    registry = _registry()
    registry.candidates[0].gate_report_path = None

    with pytest.raises(ValueError, match="no gate report path"):
        activation.activate_in_registry(
            registry,
            "challenger_x",
            threshold=0.5,
            manifest_path="m",
            gate_report_path=registry.candidates[0].gate_report_path,
            now="t",
        )


def test_rollback_restores_previous_active():
    registry = activation.activate_in_registry(
        _registry(),
        "challenger_x",
        threshold=0.5,
        manifest_path="m",
        gate_report_path="g",
        now="t1",
    )

    registry = activation.rollback_in_registry(
        registry,
        now="t2",
    )

    assert registry.active.version == "v1"
    assert registry.active.artifact_path == "models/model.pkl"
    assert registry.active.__pydantic_extra__["rolled_back_from_version"] == "challenger_x"


def _registry():
    return contracts.Registry(
        active=contracts.ActiveModelPointer(
            version="v1",
            artifact_path="models/model.pkl",
            threshold=0.5,
        ),
        candidates=[
            contracts.CandidateEntry(
                version="challenger_x",
                status=contracts.CandidateStatus.PROMOTION_ELIGIBLE,
                manifest_path="models/candidates/challenger_x/manifest.json",
                gate_report_path="models/candidates/challenger_x/gate_report.json",
            )
        ],
    )
