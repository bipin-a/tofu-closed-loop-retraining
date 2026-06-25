# Closed-Loop Model Retraining - Champion/Challenger Slice

A small, local champion/challenger slice for the job-application fraud model.
The goal is not to build a platform or chase leaderboard performance. The goal
is to prove one safety property end to end:

> A challenger can be trained, registered, evaluated, and reviewed without
> silently replacing the active model. The active pointer moves only through an
> explicit activation step after the promotion gate approves it.

This implementation is intentionally local: files, JSON, and simple CLIs. That
keeps the challenge focused on the retraining contract, the gate decision, and
the handoff to serving.

_Walkthrough video: **<add Loom/Drive/YouTube link here>**_

---

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Run the visible demo flow against your working tree:

```bash
./demo_flow.sh
```

The demo creates candidate folders under `models/candidates/` and updates
`registry.json`. It prints every command it runs and the paths it persists.
Generated candidates are gitignored.

For a non-mutating regression test of the same CLI scenarios, run:

```bash
python -m pytest tests/test_cli_smoke.py -q
```

That test copies the repo to a temp directory before running the CLIs.

---

## Manual Flow

```bash
# 1. Train and register a challenger. This does not touch models/model.pkl or
#    the active pointer.
python train_candidate.py \
  --version-prefix demo_candidate \
  --base-data data/applications_v1.csv \
  --refresh-data data/applications_v2.csv \
  --feedback-policy train-with-warnings

# Copy the printed version.
VERSION=demo_candidate_20260625TXXXXXXZ

# 2. Inspect what was persisted with the candidate.
jq '.training_snapshot, .feedback_training' \
  models/candidates/$VERSION/manifest.json

# 3. Evaluate champion vs challenger and write the gate report.
python run_gate.py --version $VERSION

jq '.decision, .reasons, .holdout_evaluation, .feedback_quality_panel' \
  models/candidates/$VERSION/gate_report.json

# 4. Try activation. On the checked-in data this should refuse because the gate
#    returns TIE_KEEP_CHAMPION, not PROMOTION_ELIGIBLE.
python activate.py --version $VERSION

# 5. Serve with the active model and threshold from registry.json.
python predict.py
```

Feedback policy options for training:

```bash
--feedback-policy strict              # quality flags withhold feedback rows
--feedback-policy train-with-warnings # append usable feedback, surface warnings
--feedback-policy disabled            # skip predictions.csv and feedback.csv
--no-feedback                         # alias for disabled
--no-base-data                        # train on applications_v2.csv:train only
```

---

## What Changed From The Starter

| Starter status quo | This slice | Why |
|---|---|---|
| `train.py` overwrites `models/model.pkl` | `train_candidate.py` writes `models/candidates/<version>/model.joblib` | Training must not silently change serving |
| No candidate manifest | `manifest.json` records features, recipe, split policy, data hash, threshold, and feedback decision | Reviewers need reproducible evidence for what trained the model |
| `promote.py` compares in-sample accuracy | `run_gate.py` evaluates champion and challenger on the same v2 holdout and applies a business-risk gate | Accuracy hides the cost of blocking legitimate applicants |
| `registry.json` only points at the active model | Registry tracks active pointer plus candidate status and evidence paths | The release path needs one local source of truth |
| `predict.py` hardcodes threshold | `predict.py` reads active artifact and threshold through `model_store.load_active_model()` | Serving policy belongs with the active model metadata |
| `predictions.csv` and `feedback.csv` are unused | Feedback is joined, quality-checked, optionally appended, and surfaced in manifests/reports | Closed-loop retraining should use feedback, but not blindly |
| No tests | Focused gate, feedback, activation, serving, and CLI tests | The gate and release guard are the parts to scrutinize |

The original starter scripts are left in place as a before-reference. The new
local workflow uses `train_candidate.py`, `run_gate.py`, `activate.py`, and
`predict.py`.

---

## Training And Registration

`train_candidate.py` creates a timestamped candidate version, trains a logistic
regression challenger, writes a candidate bundle, and registers it without moving
the active pointer.

Default training snapshot:

```text
data/applications_v1.csv
+ data/applications_v2.csv:train
+ eligible feedback rows, depending on --feedback-policy
```

`data/applications_v2.csv` is split deterministically into train and holdout.
The holdout is reserved for the gate.

Each candidate writes:

```text
models/candidates/<version>/
  model.joblib
  manifest.json
```

The manifest records:

- feature list and model recipe
- training sources
- excluded holdout rows
- training row count
- feedback rows added
- split policy and its local limitation
- data hash
- threshold
- feedback training decision

---

## Feedback Handling

`closed_loop_retraining/feedback.py` joins `predictions.csv` and `feedback.csv`
by `prediction_id`, drops `unclear`, maps `fraud -> 1` and `legit -> 0`, and
summarizes quality using production-visible fields only.

The current checked-in feedback has enough volume, but it also has warning
signals:

```text
usable feedback rows: 1829
model block rate:     3.58%
feedback fraud rate:  7.93%
positive-rate ratio:  2.21x
low-score fraud rows: 75
```

Those warnings are ambiguous. They might mean noisy review labels, or they might
mean the champion missed fraud. The implementation makes that tradeoff explicit
with policy modes:

- `strict`: withhold all feedback rows when quality flags fire.
- `train-with-warnings`: remove `unclear`, exclude holdout feature matches,
  append usable feedback rows, and record that audit is still recommended.
- `disabled`: do not read or use the feedback files.

For the demo path, `train-with-warnings` is the clearest closed-loop behavior:
feedback can train a challenger, but it does not promote the challenger by
itself. Promotion remains anchored on the holdout gate.

---

## Promotion Gate

The gate is in `closed_loop_retraining/gate.py`. It is pure decision logic over
champion/challenger metrics so it is easy to read and test.

It does not promote on accuracy. It asks whether the challenger improves the
fraud-catching outcome while preserving the business risk target:

1. **Legit-applicant blocking guardrail.** Reject if the challenger blocks too
   many additional legitimate applicants. In this domain, false positives are
   the customer-harm error, so this check runs first.
2. **Feedback quality pause.** If feedback quality flags need audit, record the
   holdout metrics but keep the champion until review. Feedback can pause or
   block; it cannot promote by itself.
3. **Meaningful fraud-catch lift.** Within guardrails, require enough additional
   true positives before declaring `PROMOTION_ELIGIBLE`. Tiny lift is treated as
   `TIE_KEEP_CHAMPION` to avoid churn.

Gate outputs:

```text
REJECT
TIE_KEEP_CHAMPION
PROMOTION_ELIGIBLE
```

`run_gate.py` persists:

```text
models/candidates/<version>/gate_report.json
```

and updates the candidate status in `registry.json`.

On the current data, a feedback-trained challenger typically catches only one
extra fraud case on the holdout and feedback quality still needs audit, so the
correct local result is:

```text
TIE_KEEP_CHAMPION
```

---

## Activation And Serving

Training and gating never move the active pointer. Only `activate.py` can do
that, and only for a candidate whose registry status is `promotion_eligible`.

```bash
python activate.py --version $VERSION
```

If the gate returned `tie_keep_champion`, activation refuses:

```text
refused: candidate '<version>' has status 'tie_keep_champion'; only a promotion_eligible candidate can be activated
```

If a candidate is eligible, activation updates `registry.active` to point at:

```text
models/candidates/<version>/model.joblib
```

and stores the previous active pointer in `rollback_to`.

Rollback is a pointer restore:

```bash
python activate.py --rollback
```

`predict.py` uses the active pointer through `model_store.load_active_model()` and
uses the active threshold from `registry.json`.

---

## Production Monitoring Notes

This repo does not build monitoring infrastructure. For this model, I would
monitor:

- **Decision/block rate.** The champion blocks about 3.6%. A material jump means
  possible over-blocking; a drop means possible missed fraud.
- **False-positive slices.** `is_vpn_or_proxy` is the important local slice
  because VPN usage drifts upward in v2 and can affect legitimate remote or
  privacy-conscious applicants.
- **Feedback pipeline health.** Coverage, unclear rate, and label latency. In
  the checked-in data, coverage is about 31.8%, unclear is about 4.0%, and median
  latency is 17 days.
- **Feedback disagreement.** Positive-rate ratio and fraud verdicts on very low
  model scores. These are currently warning signals and should trigger audit.
- **Feature drift.** `application_completion_seconds` shifts materially from v1
  to v2; most other features are stable.
- **Score and decision distribution.** The model is near-separable, so score
  distribution shifts are useful early indicators of schema or traffic changes.

In production, these signals would pause retraining, block promotion, or trigger
rollback depending on severity. They are intentionally documented here rather
than implemented as monitoring infrastructure.

---

## Deliberate Out Of Scope Choices

These are intentional simplifications for the local challenge:

- No scheduler, daemon, queue, or orchestration framework.
- No deployment, shadow serving, or canary rollout infrastructure.
- No monitoring or alerting infrastructure; only concrete monitoring guidance.
- No force-promotion CLI. Activation is deliberately gated by registry status.
- No threshold recalibration. The local slice keeps the starter threshold policy
  and records it with the model.
- No grouped or time-aware split. The synthetic labeled CSVs do not include
  applicant, employer, device, campaign, source, or event timestamp keys needed
  for that split.
- No production-grade feedback bias correction. The local implementation can
  append mature feedback rows and surface warnings, but promotion stays anchored
  to the holdout gate.
- No broad test matrix. Tests focus on the gate, feedback policy, activation
  guard, serving threshold, and documented CLI flow.

---

## Defense Notes For The Walkthrough

Questions I expect:

- **Why not accuracy?** Accuracy hides the business cost of blocking legitimate
  applicants. The gate checks false positives first, then requires meaningful
  fraud-catch lift.
- **Why can feedback train but not promote?** Feedback is fresh but can be noisy
  and shaped by the current system. It can improve a challenger, but promotion
  still needs holdout evidence and guardrails.
- **Why does activation refuse the demo candidate?** The gate returns
  `TIE_KEEP_CHAMPION`; the candidate is not `promotion_eligible`, so the release
  guard blocks the active pointer move.
- **Why `train-with-warnings`?** The warning signals may be label noise or true
  champion misses. The policy lets feedback train a challenger while preserving
  audit visibility and gate control.
- **Why local JSON/files?** The prompt asks not to build infrastructure. JSON and
  local files are enough to prove the contracts and workflow boundaries.
- **What would production add?** Scheduler, mature-label trigger, audited
  reference set, grouped/time-aware splits, shadow/canary, monitoring, approval
  workflow, and incident/remediation process.

---

## Tests

```bash
python -m pytest -q
```

Current coverage is intentionally focused:

- `tests/test_gate.py`: FPR breach rejects, tiny lift ties, clear lift can become
  promotion-eligible, feedback audit pauses.
- `tests/test_feedback.py`: feedback joins, `unclear` exclusion, label mapping,
  quality flags, holdout-match exclusion.
- `tests/test_train_candidate.py`: feedback policies, manifest row counts,
  disabled feedback path.
- `tests/test_activate.py`: activation guard and rollback mechanics.
- `tests/test_predict.py`: serving uses the active registry threshold.
- `tests/test_cli_smoke.py`: documented CLI scenarios in a temp repo.
