"""Split applications_v2 into candidate-training and gate-evaluation rows."""

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from closed_loop_retraining import config


def split_train_holdout(v2: pd.DataFrame):
    """Return deterministic ``(v2_train, v2_holdout)`` dataframes."""
    v2_train, v2_holdout = train_test_split(
        v2,
        test_size=config.HOLDOUT_FRACTION,
        random_state=config.SPLIT_SEED,
        stratify=v2[config.LABEL],
    )
    return v2_train.reset_index(drop=True), v2_holdout.reset_index(drop=True)


def split_policy() -> dict:
    """Description recorded in the candidate manifest."""
    return {
        **config.SPLIT_POLICY,
        "limitation": (
            "no applicant/employer/device/campaign/source or timestamp keys "
            "exist in the synthetic data, so grouped or time-aware splitting is "
            "not possible here; production should use those when the keys exist"
        ),
    }


def build_training_snapshot(
    base: pd.DataFrame | None,
    refresh_train: pd.DataFrame,
) -> pd.DataFrame:
    """Train on optional base data plus refresh rows not reserved for the gate."""
    frames = [refresh_train] if base is None else [base, refresh_train]
    return pd.concat(frames, ignore_index=True)


def frame_hash(df: pd.DataFrame) -> str:
    """Stable SHA-256 of the snapshot's feature and label content."""
    cols = config.FEATURES + [config.LABEL]
    canonical = df[cols].round(8).sort_values(cols).to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
