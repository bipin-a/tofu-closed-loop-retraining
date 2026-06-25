"""Train and register a challenger without moving the active pointer."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from closed_loop_retraining import config, contracts, feedback, model_store, splits

MODEL_ARTIFACT_NAME = "model.joblib"


def train_candidate(
    version_prefix: str,
    base_data: Path | None = config.APPLICATIONS_V1,
    refresh_data: Path = config.APPLICATIONS_V2,
) -> dict:
    base = pd.read_csv(base_data) if base_data else None
    refresh = pd.read_csv(refresh_data)
    predictions = pd.read_csv(config.PREDICTIONS)
    fb = pd.read_csv(config.FEEDBACK)

    refresh_train, refresh_holdout = splits.split_train_holdout(refresh)
    snapshot = splits.build_training_snapshot(base, refresh_train)
    training_sources = training_source_names(base_data, refresh_data)

    model = LogisticRegression(**config.TRAINING_RECIPE["hyperparameters"])
    model.fit(snapshot[config.FEATURES], snapshot[config.LABEL])

    # Feedback quality decides whether feedback-derived labels are eligible for
    # training. Flags route the stream to audit; they do not prove feedback wrong.
    panel = feedback.summarize_feedback_quality(predictions, fb)
    fraud_stream = panel["fraud_stream"]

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
        fraud_stream=fraud_stream,
        created_at=created_at,
    )
    model_store.write_manifest(cand_dir / "manifest.json", manifest)
    register_candidate(version=version, created_at=created_at)

    return {
        "version": version,
        "snapshot_rows": int(len(snapshot)),
        "holdout_rows": int(len(refresh_holdout)),
        "feedback_added_to_training": manifest.feedback_training.feedback_added_to_training,
        "bundle": str(cand_dir / MODEL_ARTIFACT_NAME),
    }


def build_candidate_manifest(
    version: str,
    snapshot: pd.DataFrame,
    training_sources: list[str],
    excluded_evaluation_rows: str,
    fraud_stream: dict,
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
            feedback_rows_added=0,
        ),
        split_policy=splits.split_policy(),
        data_hash=splits.frame_hash(snapshot),
        feedback_training=build_feedback_training_decision(fraud_stream),
        created_at=created_at,
    )


def training_source_names(base_data: Path | None, refresh_data: Path) -> list[str]:
    sources = []
    if base_data:
        sources.append(display_path(base_data))
    sources.append(f"{display_path(refresh_data)}:train")
    return sources


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(config.ROOT))
    except ValueError:
        return str(path)


def build_feedback_training_decision(fraud_stream: dict) -> contracts.FeedbackTrainingDecision:
    """Record whether feedback-derived labels entered this training snapshot."""
    needs_audit = fraud_stream["needs_audit"]
    return contracts.FeedbackTrainingDecision(
        feedback_added_to_training=fraud_stream["training_eligible"],
        status="withheld_for_audit" if needs_audit else "eligible",
        reason=fraud_stream["reason"],
        audit_recommended=fraud_stream["audit_recommended"],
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
    args = parser.parse_args()

    base_data = None if args.no_base_data else args.base_data
    result = train_candidate(
        args.version_prefix,
        base_data=base_data,
        refresh_data=args.refresh_data,
    )
    print(
        f"Registered candidate '{result['version']}' "
        f"(snapshot {result['snapshot_rows']} rows, holdout {result['holdout_rows']} rows, "
        f"feedback_added_to_training={result['feedback_added_to_training']})"
    )
    print(f"  bundle:   {result['bundle']}")
    print("  registry: candidate added; models/model.pkl and active pointer unchanged")


if __name__ == "__main__":
    main()
