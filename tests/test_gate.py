"""Gate decision tests — the cases that matter most.

These pass synthetic counts straight into the pure gate so each branch is
exercised without training a model. The business point being defended: the gate
follows the business target (false positives and fraud catch), not aggregate
accuracy.
"""

from closed_loop_retraining import contracts, gate


def _metrics(tp, fp, tn, fn):
    fpr = round(fp / (fp + tn), 5) if (fp + tn) else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": fpr,
        "recall": recall,
    }


def test_fpr_breach_rejected_even_with_perfect_recall():
    # Challenger catches every fraud case but over-blocks 40 legit applicants.
    # More fraud catches must not buy its way past the legit-applicant limit.
    champion = _metrics(tp=123, fp=0, tn=3474, fn=3)
    challenger = _metrics(tp=126, fp=40, tn=3434, fn=0)
    decision, reasons = gate.decide(champion, challenger)
    assert decision == contracts.GateDecision.REJECT
    assert "LEGIT APPLICANT BLOCKING LIMIT" in reasons[0]


def test_tiny_lift_returns_tie():
    # +2 fraud catches, no extra false positives: inside the tie band -> keep.
    champion = _metrics(tp=123, fp=0, tn=3474, fn=3)
    challenger = _metrics(tp=125, fp=0, tn=3474, fn=1)
    decision, _ = gate.decide(champion, challenger)
    assert decision == contracts.GateDecision.TIE_KEEP_CHAMPION


def test_clear_lift_within_guardrails_is_eligible():
    # +8 fraud catches, no extra false positives, no slice regression.
    champion = _metrics(tp=118, fp=0, tn=3474, fn=8)
    challenger = _metrics(tp=126, fp=0, tn=3474, fn=0)
    decision, _ = gate.decide(champion, challenger)
    assert decision == contracts.GateDecision.PROMOTION_ELIGIBLE


def test_feedback_audit_pauses_otherwise_eligible_candidate():
    # The model looks better on the holdout, but noisy feedback should pause
    # promotion until the stream is audited.
    champion = _metrics(tp=118, fp=0, tn=3474, fn=8)
    challenger = _metrics(tp=126, fp=0, tn=3474, fn=0)
    decision, reasons = gate.decide(champion, challenger, feedback_needs_audit=True)
    assert decision == contracts.GateDecision.TIE_KEEP_CHAMPION
    assert "FEEDBACK QUALITY REVIEW" in reasons[0]
