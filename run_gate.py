"""Evaluate a registered challenger and write its gate report."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from closed_loop_retraining import (
    config,
    contracts,
    evaluate,
    feedback,
    gate,
    model_store,
    splits,
)

STATUS_FROM_DECISION = {
    contracts.GateDecision.REJECT: contracts.CandidateStatus.REJECTED,
    contracts.GateDecision.TIE_KEEP_CHAMPION: contracts.CandidateStatus.TIE_KEEP_CHAMPION,
    contracts.GateDecision.PROMOTION_ELIGIBLE: contracts.CandidateStatus.PROMOTION_ELIGIBLE,
}


def run_gate(
    version: str,
    evaluation_data: Path = config.APPLICATIONS_V2,
) -> contracts.GateReport:
    """Evaluate one registered challenger and persist the gate result."""
    registry = model_store.load_registry()
    champion_version = registry.active.version
    candidate = model_store.find_candidate(registry, version)
    if candidate is None:
        raise SystemExit(f"no candidate '{version}' in registry.json")

    manifest = model_store.read_manifest(config.ROOT / candidate.manifest_path)
    threshold = manifest.threshold

    evaluation_frame = pd.read_csv(evaluation_data)
    predictions = pd.read_csv(config.PREDICTIONS)
    fb = pd.read_csv(config.FEEDBACK)
    _, holdout = splits.split_train_holdout(evaluation_frame)

    champion = model_store.load_artifact(config.ROOT / registry.active.artifact_path)
    challenger = model_store.load_artifact(candidate_artifact_path(version, manifest))

    champ_metrics = evaluate.evaluate_model(champion, holdout, threshold)
    chall_metrics = evaluate.evaluate_model(challenger, holdout, threshold)

    panel = feedback.summarize_feedback_quality(predictions, fb)
    decision, reasons = gate.decide(
        champ_metrics,
        chall_metrics,
        feedback_needs_audit=panel["fraud_stream"]["needs_audit"],
    )
    fraud_catch_lift = chall_metrics["tp"] - champ_metrics["tp"]

    report = build_gate_report(
        version=version,
        champion_version=champion_version,
        decision=decision,
        reasons=reasons,
        threshold=threshold,
        fraud_catch_lift=fraud_catch_lift,
        evaluation_data=evaluation_data,
        champion_metrics=champ_metrics,
        challenger_metrics=chall_metrics,
        feedback_panel=panel,
    )

    model_store.write_gate_report(gate_report_path(version), report)
    candidate.status = STATUS_FROM_DECISION[report.decision]
    candidate.gate_report_path = f"models/candidates/{version}/gate_report.json"
    model_store.save_registry(registry)
    return report


def build_gate_report(
    version: str,
    champion_version: str,
    decision: contracts.GateDecision,
    reasons: list[str],
    threshold: float,
    fraud_catch_lift: int,
    evaluation_data: Path,
    champion_metrics: dict,
    challenger_metrics: dict,
    feedback_panel: dict,
) -> contracts.GateReport:
    """Assemble the persisted report from evaluation and quality signals."""
    return contracts.GateReport(
        candidate_version=version,
        champion_version=champion_version,
        decision=decision,
        reasons=reasons,
        threshold=threshold,
        fraud_catch_lift=fraud_catch_lift,
        evaluation_recipe=build_evaluation_recipe(evaluation_data),
        holdout_evaluation=build_holdout_evaluation(champion_metrics, challenger_metrics),
        feedback_quality_panel=build_feedback_quality_panel(feedback_panel),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def build_holdout_evaluation(
    champion_metrics: dict,
    challenger_metrics: dict,
) -> contracts.HoldoutEvaluation:
    """Persist the model-performance numbers reviewers care about."""
    return contracts.HoldoutEvaluation(
        rows=champion_metrics["n"],
        positives=champion_metrics["positives"],
        negatives=champion_metrics["negatives"],
        champion=champion_metrics,
        challenger=challenger_metrics,
    )


def build_evaluation_recipe(evaluation_data: Path) -> contracts.EvaluationRecipe:
    """Record which data and split policy produced the gate holdout."""
    return contracts.EvaluationRecipe(
        evaluation_data=display_path(evaluation_data),
        holdout_selection="deterministic holdout split from evaluation_data",
        split_policy=splits.split_policy(),
    )


def build_feedback_quality_panel(feedback_panel: dict) -> contracts.FeedbackQualityPanel:
    """Persist only the feedback facts needed to explain the gate decision."""
    fraud_stream = feedback_panel["fraud_stream"]
    signals = feedback_panel["signals"]
    return contracts.FeedbackQualityPanel(
        status="needs_audit" if fraud_stream["needs_audit"] else "usable",
        reason=fraud_stream["reason"],
        audit_recommended=fraud_stream["audit_recommended"],
        coverage=signals["coverage"],
        unclear_rate=signals["unclear_rate"],
    )


def candidate_artifact_path(
    version: str,
    manifest: contracts.CandidateManifest,
) -> Path:
    return model_store.candidate_dir(version) / manifest.artifact_path


def gate_report_path(version: str) -> Path:
    return model_store.candidate_dir(version) / "gate_report.json"


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description="Gate a candidate against the champion.")
    parser.add_argument("--version", required=True, help="candidate version to evaluate")
    parser.add_argument(
        "--evaluation-data",
        type=Path,
        default=config.APPLICATIONS_V2,
        help=(
            "labeled CSV whose deterministic holdout split is used for the gate "
            "(default: data/applications_v2.csv)"
        ),
    )
    args = parser.parse_args()

    report = run_gate(args.version, evaluation_data=args.evaluation_data)
    champ = report.holdout_evaluation.champion
    chall = report.holdout_evaluation.challenger
    print(
        f"Candidate '{args.version}' vs champion "
        f"'{report.champion_version}': {report.decision.value}"
    )
    print(
        f"  holdout: champion TP {champ['tp']}/{champ['tp'] + champ['fn']} FP {champ['fp']} | "
        f"challenger TP {chall['tp']}/{chall['tp'] + chall['fn']} FP {chall['fp']} "
        f"| fraud-catch lift +{report.fraud_catch_lift}"
    )
    for reason in report.reasons:
        print(f"  - {reason}")
    print("  gate_report.json written; candidate status set; active pointer unchanged")


if __name__ == "__main__":
    main()
