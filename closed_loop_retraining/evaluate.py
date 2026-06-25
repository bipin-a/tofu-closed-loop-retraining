"""Evaluate a model on the reserved holdout rows."""

import numpy as np

from closed_loop_retraining import config

# The synthetic data has no real product-owned segments such as region, source,
# reviewer queue, or employer. This is report-only context, not a gate rule.
REPORT_ONLY_SEGMENTS = ["is_vpn_or_proxy"]


def _counts(y_true: np.ndarray, decision: np.ndarray) -> dict:
    """Return confusion counts and rates at the serving threshold."""
    tp = int(((decision == 1) & (y_true == 1)).sum())
    fp = int(((decision == 1) & (y_true == 0)).sum())
    tn = int(((decision == 0) & (y_true == 0)).sum())
    fn = int(((decision == 0) & (y_true == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": round(fpr, 5),
        "recall": round(recall, 4),
    }


def evaluate_model(model, holdout, threshold: float = config.THRESHOLD) -> dict:
    """Return holdout metrics for one model."""
    X = holdout[config.FEATURES]
    y = holdout[config.LABEL].to_numpy()
    scores = model.predict_proba(X)[:, 1]
    decision = (scores >= threshold).astype(int)

    metrics = _counts(y, decision)
    metrics["n"] = int(len(holdout))
    metrics["positives"] = int((y == 1).sum())
    metrics["negatives"] = int((y == 0).sum())

    metrics["report_only_segments"] = {}
    for col in REPORT_ONLY_SEGMENTS:
        for val in sorted(holdout[col].unique()):
            mask = (holdout[col] == val).to_numpy()
            sc = _counts(y[mask], decision[mask])
            metrics["report_only_segments"][f"{col}={val}"] = {
                "n": int(mask.sum()),
                "negatives": sc["tn"] + sc["fp"],
                "fp": sc["fp"],
                "fpr": sc["fpr"],
            }
    return metrics
