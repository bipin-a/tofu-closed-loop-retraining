"""Explicitly activate or roll back the active model pointer."""

import argparse
from datetime import datetime, timezone

from closed_loop_retraining import activation, config, model_store


def main():
    parser = argparse.ArgumentParser(description="Activate or roll back the active model pointer.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", help="promotion-eligible candidate to activate")
    group.add_argument(
        "--rollback",
        action="store_true",
        help="revert to the previous active bundle",
    )
    args = parser.parse_args()

    registry = model_store.load_registry()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if args.rollback:
        previous_version = registry.active.version
        try:
            registry = activation.rollback_in_registry(
                registry,
                now=now,
            )
        except ValueError as exc:
            raise SystemExit(f"refused: {exc}") from None
        model_store.save_registry(registry)
        print(
            f"Rolled back active pointer from '{previous_version}' to '{registry.active.version}'"
        )
        return

    candidate = model_store.find_candidate(registry, args.version)
    if candidate is None:
        raise SystemExit(f"no candidate '{args.version}' in registry.json")

    try:
        manifest = model_store.read_manifest(config.ROOT / candidate.manifest_path)
        registry = activation.activate_in_registry(
            registry,
            args.version,
            threshold=manifest.threshold,
            manifest_path=candidate.manifest_path,
            gate_report_path=candidate.gate_report_path,
            now=now,
        )
    except ValueError as exc:
        raise SystemExit(f"refused: {exc}") from None

    model_store.save_registry(registry)
    print(
        f"Activated '{args.version}' (threshold {registry.active.threshold}); "
        f"previous active '{registry.active.rollback_to['version']}' recorded for rollback"
    )


if __name__ == "__main__":
    main()
