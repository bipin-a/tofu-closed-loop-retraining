"""Train and register a challenger without moving the active pointer."""

import argparse
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from closed_loop_retraining import config, contracts, feedback, model_store, splits

MODEL_ARTIFACT_NAME = "model.joblib"


class FeedbackPolicy(str, Enum):
    STRICT = "strict"
    TRAIN_WITH_WARNINGS = "train-with-warnings"
    DISABLED = "disabled"


def train_candidate(
    version_prefix: str,
    base_data: Path | None = config.APPLICATIONS_V1,
    refresh_data: Path = config.APPLICATIONS_V2,
    feedback_policy: str = FeedbackPolicy.STRICT,
) -> dict:
    policy = FeedbackPolicy(feedback_policy)
    base = pd.read_csv(base_data) if base_data else None
    refresh = pd.read_csv(refresh_data)

    refresh_train, refresh_holdout = splits.split_train_holdout(refresh)
    snapshot = splits.build_training_snapshot(base, refresh_train)

    feedback_rows_added = 0
    if policy == FeedbackPolicy.DISABLED:
        feedback_training = build_feedback_training_decision(
            policy=policy,
            fraud_stream=None,
            feedback_rows_added=0,
        )
    else:
        predictions = pd.read_csv(config.PREDICTIONS)
        feedback_log = pd.read_csv(config.FEEDBACK)
        rows_to_exclude_from_feedback = feedback_exclusion_rows(
            policy=policy,
            snapshot=snapshot,
            refresh_holdout=refresh_holdout,
        )

        # Feedback quality decides whether feedback-derived labels are eligible for
        # training. Flags route the stream to audit; they do not prove feedback wrong.
        panel = feedback.summarize_feedback_quality(predictions, feedback_log)
        fraud_stream = panel["fraud_stream"]
        feedback_training_rows = build_feedback_rows_if_eligible(
            policy=policy,
            fraud_stream=fraud_stream,
            predictions=predictions,
            feedback_log=feedback_log,
            rows_to_exclude=rows_to_exclude_from_feedback,
        )
        feedback_rows_added = int(len(feedback_training_rows))
        feedback_training = build_feedback_training_decision(
            policy=policy,
            fraud_stream=fraud_stream,
            feedback_rows_added=feedback_rows_added,
        )

    if feedback_rows_added:
        snapshot = pd.concat([snapshot, feedback_training_rows], ignore_index=True)

    training_sources = training_source_names(
        base_data,
        refresh_data,
        feedback_rows_added=feedback_rows_added,
    )

    model = LogisticRegression(**config.TRAINING_RECIPE["hyperparameters"])
    model.fit(snapshot[config.FEATURES], snapshot[config.LABEL])

    version = model_store.timestamped_version(version_prefix)
    cand_dir = model_store.candidate_dir(version)
    cand_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cand_dir / MODEL_ARTIFACT_NAME)

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = build_candidate_manifest(
        version=version,
        snapshot=snapshot,
        training_sources=training_sources,
        excluded_evaluation_rows=f"{display_path(refresh_data)}:holdout",
        feedback_training=feedback_training,
        feedback_rows_added=feedback_rows_added,
        created_at=created_at,
    )
    model_store.write_manifest(cand_dir / "manifest.json", manifest)
    register_candidate(version=version, created_at=created_at)

    return {
        "version": version,
        "snapshot_rows": int(len(snapshot)),
        "holdout_rows": int(len(refresh_holdout)),
        "feedback_added_to_training": manifest.feedback_training.feedback_added_to_training,
        "feedback_status": manifest.feedback_training.status,
        "bundle": str(cand_dir / MODEL_ARTIFACT_NAME),
    }


def build_candidate_manifest(
    version: str,
    snapshot: pd.DataFrame,
    training_sources: list[str],
    excluded_evaluation_rows: str,
    feedback_training: contracts.FeedbackTrainingDecision,
    feedback_rows_added: int,
    created_at: str,
) -> contracts.CandidateManifest:
    """Build the manifest that travels with the candidate artifact."""
    return contracts.CandidateManifest(
        version=version,
        artifact_path=MODEL_ARTIFACT_NAME,
        model_type=config.TRAINING_RECIPE["model_type"],
        hyperparameters=config.TRAINING_RECIPE["hyperparameters"],
        schema_version=config.SCHEMA_VERSION,
        preprocessor_version=config.PREPROCESSOR_VERSION,
        feature_list=config.FEATURES,
        threshold=config.THRESHOLD,
        threshold_policy="fixed_threshold_v1",
        training_snapshot=contracts.TrainingSnapshot(
            sources=training_sources,
            excluded_evaluation_rows=excluded_evaluation_rows,
            rows=int(len(snapshot)),
            feedback_rows_added=feedback_rows_added,
        ),
        split_policy=splits.split_policy(),
        data_hash=splits.frame_hash(snapshot),
        feedback_training=feedback_training,
        created_at=created_at,
    )


def build_feedback_rows_if_eligible(
    policy: FeedbackPolicy,
    fraud_stream: dict,
    predictions: pd.DataFrame,
    feedback_log: pd.DataFrame,
    rows_to_exclude: pd.DataFrame,
) -> pd.DataFrame:
    if policy == FeedbackPolicy.STRICT and not fraud_stream["training_eligible"]:
        return pd.DataFrame(columns=config.FEATURES + [config.LABEL])

    return feedback.build_feedback_training_rows(
        predictions=predictions,
        feedback=feedback_log,
        feature_columns=config.FEATURES,
        label_column=config.LABEL,
        rows_to_exclude=rows_to_exclude,
    )


def feedback_exclusion_rows(
    policy: FeedbackPolicy,
    snapshot: pd.DataFrame,
    refresh_holdout: pd.DataFrame,
) -> pd.DataFrame:
    if policy == FeedbackPolicy.TRAIN_WITH_WARNINGS:
        return refresh_holdout
    return pd.concat([snapshot, refresh_holdout], ignore_index=True)


def training_source_names(
    base_data: Path | None,
    refresh_data: Path,
    feedback_rows_added: int,
) -> list[str]:
    sources = []
    if base_data:
        sources.append(display_path(base_data))
    sources.append(f"{display_path(refresh_data)}:train")
    if feedback_rows_added:
        sources.append(f"{display_path(config.FEEDBACK)}:eligible_feedback")
    return sources


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def build_feedback_training_decision(
    policy: FeedbackPolicy,
    fraud_stream: dict | None,
    feedback_rows_added: int,
) -> contracts.FeedbackTrainingDecision:
    """Record whether feedback-derived labels entered this training snapshot."""
    if policy == FeedbackPolicy.DISABLED:
        return contracts.FeedbackTrainingDecision(
            feedback_added_to_training=False,
            status="disabled",
            reason="feedback training disabled by CLI; trained on labeled CSV snapshot only",
            audit_recommended=False,
        )

    needs_audit = bool(fraud_stream["needs_audit"])
    audit_recommended = bool(fraud_stream["audit_recommended"])
    added_rows = feedback_rows_added > 0

    if policy == FeedbackPolicy.TRAIN_WITH_WARNINGS:
        if added_rows:
            status = "trained_with_feedback_warnings"
            warning = (
                "; quality warnings surfaced for gate/audit review"
                if needs_audit
                else ""
            )
            reason = (
                "feedback policy allowed usable fraud/legit feedback into challenger "
                f"training after excluding unclear labels{warning}"
            )
        else:
            status = "trained_with_feedback_warnings_no_new_rows"
            reason = (
                "feedback policy allowed training with warnings, but no non-duplicate "
                "feedback rows remained after excluding holdout feature matches"
            )

        return contracts.FeedbackTrainingDecision(
            feedback_added_to_training=added_rows,
            status=status,
            reason=reason,
            audit_recommended=audit_recommended,
        )

    if needs_audit:
        status = "withheld_for_audit"
        reason = fraud_stream["reason"]
    elif added_rows:
        status = "eligible"
        reason = fraud_stream["reason"]
    else:
        status = "eligible_no_new_rows"
        reason = (
            f"{fraud_stream['reason']}; no non-duplicate feedback rows remained "
            "after excluding training and holdout feature matches"
        )

    return contracts.FeedbackTrainingDecision(
        feedback_added_to_training=added_rows,
        status=status,
        reason=reason,
        audit_recommended=audit_recommended,
    )


def register_candidate(version: str, created_at: str) -> None:
    """Add the candidate to registry.json without changing the active pointer."""
    registry = model_store.load_registry()
    model_store.upsert_candidate(
        registry,
        contracts.CandidateEntry(
            version=version,
            status=contracts.CandidateStatus.CANDIDATE,
            manifest_path=f"models/candidates/{version}/manifest.json",
            gate_report_path=None,
            created_at=created_at,
        ),
    )
    model_store.save_registry(registry)


def main():
    parser = argparse.ArgumentParser(description="Train and register a challenger candidate.")
    parser.add_argument(
        "--version-prefix",
        default="challenger",
        help=(
            "candidate version prefix; a UTC timestamp suffix is added "
            "(default: challenger)"
        ),
    )
    base_group = parser.add_mutually_exclusive_group()
    base_group.add_argument(
        "--base-data",
        type=Path,
        default=config.APPLICATIONS_V1,
        help=(
            "historical training CSV added before refresh rows "
            "(default: data/applications_v1.csv)"
        ),
    )
    base_group.add_argument(
        "--no-base-data",
        action="store_true",
        help="train only on the refresh-data train split",
    )
    parser.add_argument(
        "--refresh-data",
        type=Path,
        default=config.APPLICATIONS_V2,
        help="newer labeled CSV split into train/holdout (default: data/applications_v2.csv)",
    )
    feedback_group = parser.add_mutually_exclusive_group()
    feedback_group.add_argument(
        "--feedback-policy",
        choices=[policy.value for policy in FeedbackPolicy],
        default=FeedbackPolicy.STRICT.value,
        help=(
            "feedback handling: strict blocks training on quality flags; "
            "train-with-warnings appends usable feedback while surfacing warnings; "
            "disabled skips feedback entirely (default: strict)"
        ),
    )
    feedback_group.add_argument(
        "--use-feedback",
        dest="feedback_policy",
        action="store_const",
        const=FeedbackPolicy.STRICT.value,
        help="evaluate feedback.csv using strict quality gating",
    )
    feedback_group.add_argument(
        "--no-feedback",
        dest="feedback_policy",
        action="store_const",
        const=FeedbackPolicy.DISABLED.value,
        help="train only on labeled application CSVs; do not read or append feedback.csv",
    )
    args = parser.parse_args()

    base_data = None if args.no_base_data else args.base_data
    result = train_candidate(
        args.version_prefix,
        base_data=base_data,
        refresh_data=args.refresh_data,
        feedback_policy=args.feedback_policy,
    )
    print(
        f"Registered candidate '{result['version']}' "
        f"(snapshot {result['snapshot_rows']} rows, holdout {result['holdout_rows']} rows, "
        f"feedback_added_to_training={result['feedback_added_to_training']}, "
        f"feedback_status={result['feedback_status']})"
    )
    print(f"  bundle:   {result['bundle']}")
    print("  registry: candidate added; models/model.pkl and active pointer unchanged")


if __name__ == "__main__":
    main()
