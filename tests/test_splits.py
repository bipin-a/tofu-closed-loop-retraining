"""Split-policy tests for the local reference holdout."""

import pandas as pd

from closed_loop_retraining import config, splits


def test_v2_split_is_deterministic_and_stratified():
    v2 = pd.read_csv(config.APPLICATIONS_V2)

    train_a, holdout_a = splits.split_train_holdout(v2)
    train_b, holdout_b = splits.split_train_holdout(v2)
    model_columns = config.FEATURES + [config.LABEL]

    assert len(train_a) + len(holdout_a) == len(v2)
    assert train_a[model_columns].equals(train_b[model_columns])
    assert holdout_a[model_columns].equals(holdout_b[model_columns])
    assert round(float(holdout_a[config.LABEL].mean()), 3) == round(
        float(v2[config.LABEL].mean()), 3
    )


def test_base_snapshot_combines_v1_with_v2_train_only():
    v1 = pd.read_csv(config.APPLICATIONS_V1)
    v2 = pd.read_csv(config.APPLICATIONS_V2)
    v2_train, v2_holdout = splits.split_train_holdout(v2)

    snapshot = splits.build_training_snapshot(v1, v2_train)

    assert len(snapshot) == len(v1) + len(v2_train)
    assert len(snapshot) + len(v2_holdout) == len(v1) + len(v2)
    shuffled = snapshot.sample(frac=1, random_state=7)
    assert splits.frame_hash(snapshot) == splits.frame_hash(shuffled)


def test_training_snapshot_can_exclude_base_data():
    v2 = pd.read_csv(config.APPLICATIONS_V2)
    v2_train, _ = splits.split_train_holdout(v2)

    snapshot = splits.build_training_snapshot(None, v2_train)

    assert len(snapshot) == len(v2_train)
    assert snapshot[config.FEATURES + [config.LABEL]].equals(
        v2_train[config.FEATURES + [config.LABEL]]
    )
