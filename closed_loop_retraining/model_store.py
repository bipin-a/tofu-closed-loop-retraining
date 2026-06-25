"""Local file-backed model registry and artifact helpers."""

import json
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from pydantic import BaseModel

from closed_loop_retraining import config, contracts


def load_registry() -> contracts.Registry:
    """Validate registry.json before callers use active/candidate state."""
    return contracts.Registry.model_validate(read_json(config.REGISTRY_PATH))


def save_registry(registry: contracts.Registry) -> None:
    write_json(config.REGISTRY_PATH, registry)


def candidate_dir(version: str) -> Path:
    return config.CANDIDATES_DIR / version


def timestamped_version(prefix: str = "challenger") -> str:
    """Return a sortable candidate version with a UTC timestamp suffix."""
    return f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"


def write_json(path: Path, data: BaseModel | dict[str, Any]) -> None:
    """Serialize JSON with Pydantic validation preserved at the boundary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def read_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_manifest(path: Path) -> contracts.CandidateManifest:
    return contracts.CandidateManifest.model_validate(read_json(path))


def write_manifest(path: Path, manifest: contracts.CandidateManifest) -> None:
    write_json(path, manifest)


def write_gate_report(path: Path, report: contracts.GateReport) -> None:
    write_json(path, report)


def upsert_candidate(
    registry: contracts.Registry,
    entry: contracts.CandidateEntry,
) -> contracts.Registry:
    """Add or replace a candidate entry by version. Never touches ``active``."""
    candidates = [c for c in registry.candidates if c.version != entry.version]
    candidates.append(entry)
    registry.candidates = candidates
    return registry


def find_candidate(
    registry: contracts.Registry,
    version: str,
) -> contracts.CandidateEntry | None:
    return next((c for c in registry.candidates if c.version == version), None)


def load_artifact(path: Path):
    """Load a joblib candidate or legacy pickle champion artifact."""
    if path.suffix == ".joblib":
        model = joblib.load(path)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as f:
                model = pickle.load(f)

    if model.__class__.__name__ == "LogisticRegression" and not hasattr(model, "multi_class"):
        model.multi_class = "auto"
    return model


def load_active_model() -> tuple[Any, str, float]:
    """Return the model, version, and threshold from registry metadata."""
    registry = load_registry()
    active = registry.active
    model = load_artifact(config.ROOT / active.artifact_path)
    return model, active.version, active.threshold
