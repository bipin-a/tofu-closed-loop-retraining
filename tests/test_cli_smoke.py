"""Smoke-test the documented CLI scenarios."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from closed_loop_retraining import config, contracts


def test_cli_strict_feedback_withholds_current_feedback(tmp_path, capsys):
    challenge_root = _copy_repo(tmp_path)

    version = _train_candidate(
        challenge_root,
        "--version-prefix",
        "strict_smoke",
        "--feedback-policy",
        "strict",
    )
    manifest = _manifest(challenge_root, version)

    assert manifest.feedback_training.status == "withheld_for_audit"
    assert manifest.training_snapshot.feedback_rows_added == 0
    _note(
        capsys,
        f"strict feedback: {version} withheld feedback for audit",
    )


def test_cli_no_base_no_feedback_uses_refresh_train_only(tmp_path, capsys):
    challenge_root = _copy_repo(tmp_path)

    version = _train_candidate(
        challenge_root,
        "--version-prefix",
        "no_feedback_smoke",
        "--no-base-data",
        "--no-feedback",
    )
    manifest = _manifest(challenge_root, version)

    assert manifest.feedback_training.status == "disabled"
    assert manifest.training_snapshot.sources == ["data/applications_v2.csv:train"]
    _note(
        capsys,
        f"no feedback/no base: {version} trained on refresh split only",
    )


def test_cli_train_with_warnings_adds_feedback_rows(tmp_path, capsys):
    challenge_root = _copy_repo(tmp_path)

    version = _train_candidate(
        challenge_root,
        "--version-prefix",
        "warning_smoke",
        "--feedback-policy",
        "train-with-warnings",
    )
    manifest = _manifest(challenge_root, version)

    assert manifest.feedback_training.status == "trained_with_feedback_warnings"
    assert manifest.training_snapshot.feedback_rows_added > 0
    _note(
        capsys,
        f"train-with-warnings: {version} added "
        f"{manifest.training_snapshot.feedback_rows_added} feedback rows",
    )


def test_cli_gate_then_activation_guard_keeps_active_pointer(tmp_path, capsys):
    challenge_root = _copy_repo(tmp_path)

    version = _train_candidate(
        challenge_root,
        "--version-prefix",
        "gate_smoke",
        "--feedback-policy",
        "train-with-warnings",
    )

    gate = _run(challenge_root, "run_gate.py", "--version", version)
    assert gate.returncode == 0, gate.stderr
    assert "TIE_KEEP_CHAMPION" in gate.stdout

    activation = _run(challenge_root, "activate.py", "--version", version)
    assert activation.returncode != 0
    assert "promotion_eligible" in activation.stderr

    registry = contracts.Registry.model_validate(
        json.loads((challenge_root / "registry.json").read_text())
    )
    assert registry.active.version == "v1"

    candidate = next(c for c in registry.candidates if c.version == version)
    assert candidate.status == contracts.CandidateStatus.TIE_KEEP_CHAMPION

    report = contracts.GateReport.model_validate(
        json.loads((challenge_root / candidate.gate_report_path).read_text())
    )
    assert report.decision == contracts.GateDecision.TIE_KEEP_CHAMPION
    _note(
        capsys,
        f"gate + activation guard: {version} stayed {candidate.status.value}; "
        "active pointer remains v1",
    )


def _copy_repo(tmp_path: Path) -> Path:
    target = tmp_path / "challenge"
    shutil.copytree(
        config.ROOT,
        target,
        ignore=shutil.ignore_patterns(
            ".git",
            ".pytest_cache",
            "__pycache__",
            "*.egg-info",
            "models/candidates",
            "reference",
        ),
    )
    return target


def _run(challenge_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=challenge_root,
        check=False,
        capture_output=True,
        text=True,
    )


def _note(capsys, message: str) -> None:
    with capsys.disabled():
        print(f"\n[cli smoke] {message}", flush=True)


def _train_candidate(challenge_root: Path, *args: str) -> str:
    train = _run(challenge_root, "train_candidate.py", *args)
    assert train.returncode == 0, train.stderr
    return _candidate_version(train.stdout)


def _manifest(challenge_root: Path, version: str) -> contracts.CandidateManifest:
    manifest_path = challenge_root / "models" / "candidates" / version / "manifest.json"
    return contracts.CandidateManifest.model_validate(
        json.loads(manifest_path.read_text())
    )


def _candidate_version(stdout: str) -> str:
    match = re.search(r"Registered candidate '([^']+)'", stdout)
    assert match, stdout
    return match.group(1)
