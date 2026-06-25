"""Feedback quality checks using only production-visible fields.

Feedback can close the loop only after basic quality checks. This module joins
prediction logs to feedback, excludes unclear labels from training, and flags
streams that need audit before they can influence retraining.
"""

import pandas as pd

# Volume is checked separately from quality: enough rows to inspect the loop is
# not the same as clean enough to train on.
MIN_USABLE_FEEDBACK_ROWS = 500

# A fraud verdict on a very low model score is strong disagreement. This does
# not prove the feedback is wrong; it means the stream needs audit before use.
CONFIDENT_DISAGREEMENT_SCORE = 0.10

# If feedback says "fraud" much more often than the model blocks, flag it. This
# can mean noisy feedback, stale model behavior, or changed traffic.
POSITIVE_RATE_RATIO_SUSPICIOUS = 1.5
SECONDS_PER_DAY = 86400.0


def join_feedback(predictions: pd.DataFrame, feedback: pd.DataFrame):
    """Inner-join on prediction_id and map verdicts to labels.

    Drops ``unclear`` from training labels, but summarize_feedback_quality reports the dropped
    count and rate so production can monitor feedback quality.
    """
    joined = feedback.merge(predictions, on="prediction_id", how="inner")
    n_unclear = int((joined["verdict"] == "unclear").sum())
    usable = joined[joined["verdict"].isin(["fraud", "legit"])].copy()
    usable["feedback_label"] = (usable["verdict"] == "fraud").astype(int)
    return usable, n_unclear


def build_feedback_training_rows(
    predictions: pd.DataFrame,
    feedback: pd.DataFrame,
    feature_columns: list[str],
    label_column: str,
    rows_to_exclude: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert eligible feedback into model-ready rows.

    The synthetic prediction log has no applicant or event key that is shared
    with the labeled training CSVs. To protect the gate holdout and avoid
    duplicate training rows, the local slice uses a feature-row anti-join
    against rows already represented in training or evaluation.
    """
    usable, _ = join_feedback(predictions, feedback)
    if usable.empty:
        return pd.DataFrame(columns=feature_columns + [label_column])

    rows = usable[feature_columns].copy()
    rows[label_column] = usable["feedback_label"].astype(int)
    rows = rows[feature_columns + [label_column]]

    if rows_to_exclude is not None:
        rows = _drop_feature_matches(rows, rows_to_exclude, feature_columns)

    return rows.drop_duplicates(subset=feature_columns, keep="last").reset_index(drop=True)


def _drop_feature_matches(
    rows: pd.DataFrame,
    rows_to_exclude: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    if rows.empty or rows_to_exclude.empty:
        return rows

    represented = rows_to_exclude[feature_columns].drop_duplicates()
    marker = "__excluded_feature_match"
    marked = rows.merge(
        represented.assign(**{marker: True}),
        on=feature_columns,
        how="left",
    )
    return marked[marked[marker].isna()].drop(columns=[marker])


def _rate(count: int | float, total: int) -> float:
    return float(count / total) if total else 0.0


def readiness(usable_rows: int) -> dict:
    """Volume trigger: are there enough usable rows to inspect the loop?"""
    return {
        "min_usable_feedback_rows": MIN_USABLE_FEEDBACK_ROWS,
        "usable_feedback_rows": int(usable_rows),
        "volume_ready": bool(usable_rows >= MIN_USABLE_FEEDBACK_ROWS),
    }


def _latency_summary(usable: pd.DataFrame) -> dict | None:
    if not {"timestamp", "feedback_timestamp"}.issubset(usable.columns) or usable.empty:
        return None

    latency_days = (
        pd.to_datetime(usable["feedback_timestamp"]) - pd.to_datetime(usable["timestamp"])
    ).dt.total_seconds() / SECONDS_PER_DAY
    return {
        "median": round(float(latency_days.median()), 1),
        "min": round(float(latency_days.min()), 1),
        "max": round(float(latency_days.max()), 1),
    }


def _quality_flags(positive_rate_ratio: float, low_score_fraud_count: int) -> list[str]:
    flags = []
    if positive_rate_ratio >= POSITIVE_RATE_RATIO_SUSPICIOUS:
        flags.append("feedback_fraud_rate_high_vs_model_block_rate")
    if low_score_fraud_count:
        flags.append("fraud_feedback_on_very_low_model_scores")
    return flags


def summarize_feedback_quality(predictions: pd.DataFrame, feedback: pd.DataFrame) -> dict:
    """Summarize feedback quality and decide if feedback can train the model."""
    usable, n_unclear = join_feedback(predictions, feedback)
    n_pred = int(len(predictions))
    model_block_rate = _rate(predictions["decision"].sum(), n_pred)

    fraud = usable[usable["verdict"] == "fraud"]
    n_fraud = int(len(fraud))
    n_legit = int((usable["verdict"] == "legit").sum())
    n_usable = int(len(usable))
    feedback_fraud_rate = _rate(n_fraud, n_usable)
    positive_rate_ratio = feedback_fraud_rate / model_block_rate if model_block_rate else 0.0

    # Strong disagreement is a fraud verdict on a record the model scored as
    # very low risk. This is a quality flag, not a truth judgment.
    low_score_fraud_count = int((fraud["score"] < CONFIDENT_DISAGREEMENT_SCORE).sum())
    low_score_fraud_rate = _rate(low_score_fraud_count, n_fraud)

    labeled = n_usable + n_unclear
    coverage = _rate(labeled, n_pred)
    unclear_rate = _rate(n_unclear, labeled)

    quality_flags = _quality_flags(positive_rate_ratio, low_score_fraud_count)
    feedback_eligible_for_training = not quality_flags and n_usable >= MIN_USABLE_FEEDBACK_ROWS

    signals = {
        "predictions_rows": n_pred,
        "model_block_rate": round(model_block_rate, 4),
        "feedback_fraud_count": n_fraud,
        "feedback_legit_count": n_legit,
        "unclear_dropped": n_unclear,
        "feedback_fraud_rate": round(feedback_fraud_rate, 4),
        "positive_rate_ratio": round(positive_rate_ratio, 3),
        "low_score_fraud_count": low_score_fraud_count,
        "low_score_fraud_rate": round(low_score_fraud_rate, 3),
        "coverage": round(coverage, 4),
        "unclear_rate": round(unclear_rate, 4),
        "quality_flags": quality_flags,
        "feedback_eligible_for_training": feedback_eligible_for_training,
        **readiness(n_usable),
    }
    latency = _latency_summary(usable)
    if latency:
        signals["label_latency_days"] = latency

    fraud_stream = {
        "stream": "fraud/recall",
        "needs_audit": bool(quality_flags),
        "training_eligible": feedback_eligible_for_training,
        "promotion_role": (
            "advisory_only" if quality_flags else "secondary_negative_check"
        ),
        "reason": (
            "production-visible feedback quality flags were raised; withhold "
            "from training while unresolved and route to audit"
            if quality_flags
            else "enough usable feedback and no basic quality flags"
        ),
        "audit_recommended": bool(quality_flags),
    }
    # The legit/FPR stream is an over-blocking safety check: it can pause or
    # block a promotion, but it is never used to train and never promotes.
    legit_stream = {
        "stream": "legit/FPR",
        "training_eligible": False,
        "promotion_role": "secondary_negative_check",
        "reason": "self-consistent over-blocking evidence; can pause/block, never promote",
    }
    return {
        "signals": signals,
        "fraud_stream": fraud_stream,
        "legit_stream": legit_stream,
        "note": (
            "Blind feedback checks use only prediction logs and feedback verdicts. "
            "Flags mean audit is needed before training, not that feedback is proven wrong."
        ),
    }
