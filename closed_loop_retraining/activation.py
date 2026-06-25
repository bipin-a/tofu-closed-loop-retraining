"""Pure active-pointer transforms for activation and rollback."""

from closed_loop_retraining import contracts


def activate_in_registry(
    registry: contracts.Registry,
    version: str,
    threshold: float,
    *,
    manifest_path: str,
    gate_report_path: str | None,
    now: str,
) -> contracts.Registry:
    """Move the active pointer only for a promotion-eligible candidate."""
    registry = contracts.Registry.model_validate(registry)
    candidate = next((c for c in registry.candidates if c.version == version), None)
    if candidate is None:
        raise ValueError(f"no candidate '{version}' in registry")
    if candidate.status != contracts.CandidateStatus.PROMOTION_ELIGIBLE:
        raise ValueError(
            f"candidate '{version}' has status '{candidate.status.value}'; only a "
            "promotion_eligible candidate can be activated"
        )
    if not gate_report_path:
        raise ValueError(f"candidate '{version}' has no gate report path")

    previous_active = registry.active.model_dump(mode="json")
    registry.active = contracts.ActiveModelPointer(
        version=version,
        artifact_path=f"models/candidates/{version}/model.joblib",
        threshold=threshold,
        manifest_path=manifest_path,
        gate_report_path=gate_report_path,
        activated_at=now,
        rollback_to=previous_active,
    )
    candidate.status = contracts.CandidateStatus.ACTIVE
    return registry


def rollback_in_registry(
    registry: contracts.Registry,
    *,
    now: str,
) -> contracts.Registry:
    """Restore the previously active bundle recorded at activation."""
    registry = contracts.Registry.model_validate(registry)
    previous = registry.active.rollback_to
    if not previous:
        raise ValueError("active bundle has no rollback target; nothing to roll back to")

    restored = dict(previous)
    restored.update(
        {
            "rolled_back_at": now,
            "rolled_back_from_version": registry.active.version,
        }
    )
    registry.active = contracts.ActiveModelPointer.model_validate(restored)
    return registry
