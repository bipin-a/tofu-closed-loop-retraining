"""Business-risk promotion gate over champion/challenger metrics."""

from closed_loop_retraining import contracts

# Do not promote on accuracy. Promote only when the challenger improves the
# primary outcome while preserving the business risk target.
#
# Local demo thresholds, not calibrated production policy. In a real product,
# the risk owner would set these from the cost of blocking legitimate applicants
# versus missing fraud.
MAX_EXTRA_LEGIT_BLOCK_RATE = 0.005
MAX_EXTRA_LEGIT_APPLICANTS_BLOCKED = 5
MIN_EXTRA_FRAUD_CASES_CAUGHT = 5


def decide(
    champion: dict,
    challenger: dict,
    feedback_needs_audit: bool = False,
) -> tuple[contracts.GateDecision, list[str]]:
    """Return the promotion decision and the reasons a reviewer should read."""
    reasons = []

    # Do not quietly over-block applicants to catch more fraud.
    legit_block_rate_ok = challenger["fpr"] <= champion["fpr"] + MAX_EXTRA_LEGIT_BLOCK_RATE
    legit_block_count_ok = (
        challenger["fp"] <= champion["fp"] + MAX_EXTRA_LEGIT_APPLICANTS_BLOCKED
    )
    if not (legit_block_rate_ok and legit_block_count_ok):
        reasons.append(
            "LEGIT APPLICANT BLOCKING LIMIT breached: challenger blocked "
            f"{challenger['fp']} legit applicants (rate {challenger['fpr']}) vs "
            f"champion {champion['fp']} (rate {champion['fpr']}); allowed increase "
            f"+{MAX_EXTRA_LEGIT_APPLICANTS_BLOCKED} applicants / "
            f"+{MAX_EXTRA_LEGIT_BLOCK_RATE} rate."
        )
        return contracts.GateDecision.REJECT, reasons

    if feedback_needs_audit:
        reasons.append(
            "FEEDBACK QUALITY REVIEW required: holdout metrics are recorded, "
            "but promotion waits until feedback quality flags are audited."
        )
        return contracts.GateDecision.TIE_KEEP_CHAMPION, reasons

    # Small improvements are treated as ties to avoid churn on noise.
    lift = challenger["tp"] - champion["tp"]
    if lift >= MIN_EXTRA_FRAUD_CASES_CAUGHT:
        reasons.append(
            f"Within all guardrails and catches +{lift} more fraud cases "
            f"(>= {MIN_EXTRA_FRAUD_CASES_CAUGHT} needed): promotion-eligible."
        )
        return contracts.GateDecision.PROMOTION_ELIGIBLE, reasons

    reasons.append(
        f"Within all guardrails but catches only +{lift} more fraud cases "
        f"(< {MIN_EXTRA_FRAUD_CASES_CAUGHT} needed): keep champion, no churn on noise."
    )
    return contracts.GateDecision.TIE_KEEP_CHAMPION, reasons
