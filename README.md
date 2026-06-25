# Closed-Loop Retraining: Champion/Challenger Slice

Small local implementation for the job-application fraud model. It proves one
workflow boundary:

> Train and evaluate challengers without silently replacing production. Only an
> explicit activation step can move the active pointer, and only after the gate
> marks a candidate `promotion_eligible`.

_Walkthrough video: **<add Loom/Drive/YouTube link here>**_

## Run It

```bash
# Recommended
uv sync --extra dev
uv run pytest -q

# Fallback if you do not use uv
python -m pip install -e ".[dev]"
python -m pytest -q
```

Visible demo, mutates local `registry.json` and writes `models/candidates/...`:

```bash
uv run bash demo_flow.sh
# or, inside an activated environment:
# ./demo_flow.sh
```

Non-mutating smoke test of the same CLI paths:

```bash
uv run pytest tests/test_cli_smoke.py -q
```

Manual path:

```bash
uv run python train_candidate.py \
  --version-prefix demo_candidate \
  --feedback-policy train-with-warnings

VERSION=<printed_version>

jq '.training_snapshot, .feedback_training' models/candidates/$VERSION/manifest.json
uv run python run_gate.py --version $VERSION
jq '.decision, .reasons, .holdout_evaluation' models/candidates/$VERSION/gate_report.json
uv run python activate.py --version $VERSION
uv run python predict.py
```

On the checked-in data, activation should refuse because the gate returns
`TIE_KEEP_CHAMPION`, not `PROMOTION_ELIGIBLE`.

## What Changed

| Starter | This implementation | Reason |
|---|---|---|
| `train.py` overwrites `models/model.pkl` | `train_candidate.py` writes `models/candidates/<version>/` | Training cannot silently change serving |
| No manifest | Candidate `manifest.json` records recipe, sources, hash, threshold, feedback decision | Make training evidence reviewable |
| `promote.py` compares training accuracy | `run_gate.py` uses a business-risk gate on a v2 holdout | Accuracy hides applicant harm |
| Registry only points at active model | Registry tracks active pointer + candidate status/report paths | Needed for release control |
| `predict.py` hardcodes threshold | Serving reads active artifact + threshold from registry metadata | Threshold belongs with active model metadata |
| Feedback files unused | Feedback is quality-checked and optionally appended to training | Close the loop without blindly trusting feedback |

## Core Flow

```text
train_candidate.py        run_gate.py                    activate.py
creates candidate   ->    sets candidate status    ->     moves active pointer
status=candidate          rejected / tie / eligible       only if eligible
active unchanged          active unchanged                rollback metadata saved
```

Candidate artifact layout:

```text
models/candidates/<version>/
  model.joblib
  manifest.json
  gate_report.json   # after run_gate.py
```

Generated candidates are gitignored.

## Feedback Policy

`closed_loop_retraining/feedback.py` joins `predictions.csv` and `feedback.csv`,
drops `unclear`, maps `fraud -> 1` and `legit -> 0`, and computes blind quality
signals using only production-visible fields.

Current data has enough feedback volume, but warning signals:

```text
usable feedback rows: 1829
model block rate:     3.58%
feedback fraud rate:  7.93%
positive-rate ratio:  2.21x
low-score fraud rows: 75
```

Training supports three modes:

```bash
--feedback-policy strict              # warnings withhold feedback rows
--feedback-policy train-with-warnings # append usable rows, keep audit warning
--feedback-policy disabled            # skip predictions.csv and feedback.csv
--no-feedback                         # disabled alias
--no-base-data                        # train on applications_v2.csv:train only
```

For the demo I use `train-with-warnings`: feedback can train a challenger, but
feedback cannot promote a challenger by itself. Promotion is still decided by the
holdout gate.

## Promotion Gate

The gate is `closed_loop_retraining/gate.py`. It is intentionally small and pure.
It does not promote on accuracy.

Order of checks:

1. **Legit-applicant blocking guardrail.** Reject if the challenger blocks too
   many extra legitimate applicants.
2. **Feedback quality pause.** If feedback quality needs audit, keep the champion
   even if holdout metrics are recorded.
3. **Meaningful fraud-catch lift.** Promote only when the challenger catches
   enough additional fraud within the guardrails. Tiny lift is a tie.

Outputs:

```text
REJECT
TIE_KEEP_CHAMPION
PROMOTION_ELIGIBLE
```

On the current data, the challenger usually catches only +1 extra fraud case and
feedback still needs audit, so the gate returns `TIE_KEEP_CHAMPION`.

## Serving And Activation

`activate.py` is the release switch. It refuses unless the registry status is
`promotion_eligible` and a gate report exists.

```bash
python activate.py --version $VERSION
python activate.py --rollback
```

Activation updates `registry.active` to the candidate bundle and stores the
previous active pointer in `rollback_to`. Rollback restores that pointer.

`predict.py` loads the active model through `model_store.load_active_model()` and
uses the active threshold from `registry.json`.

## Production Monitoring I Would Add

Not implemented here, per the prompt. For this model I would monitor:

- decision/block rate around the current ~3.6% baseline
- false-positive rate for `is_vpn_or_proxy` applicants
- feedback coverage, unclear rate, and label latency
- feedback disagreement signals such as high fraud rate vs model block rate
- feature drift, especially `application_completion_seconds`
- score distribution and decision-rate shifts

These signals would pause retraining, block promotion, or trigger rollback. They
are documented here rather than built as infrastructure.

## Intentionally Out Of Scope

- no scheduler, queue, daemon, or deployment infrastructure
- no shadow/canary implementation
- no monitoring/alerting implementation
- no force-promotion flag
- no threshold recalibration
- no grouped/time-aware split because the synthetic labeled CSV lacks entity and
  event-time keys
- no production-grade feedback bias correction
- focused tests instead of broad coverage

## Tests

```bash
python -m pytest -q
```

Important tests:

- `tests/test_gate.py`: reject, tie, eligible, feedback-audit pause
- `tests/test_train_candidate.py`: feedback modes and manifest row counts
- `tests/test_activate.py`: activation guard and rollback
- `tests/test_predict.py`: serving threshold from registry metadata
- `tests/test_cli_smoke.py`: documented CLI scenarios in a temp repo
