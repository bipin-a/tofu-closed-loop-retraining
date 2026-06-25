# Closed-Loop Model Retraining — Champion/Challenger Slice

A small, local champion/challenger slice for the job-application fraud model.
The point is not to build a platform or maximize model performance; it is to
prove one safety property end-to-end:

> A new model can be trained and evaluated without silently replacing
> production, and it only becomes eligible to serve if it passes a
> **business-risk** gate.

The design north star is the stage-1 design doc in `design/`.
This repo builds a deliberately small slice of it: train a challenger, register
it as a candidate bundle, evaluate it on a clean holdout, judge it with a
defensible gate, and only move the active pointer through an explicit, separate
step.

This is intentionally **not** an automated controller. There is no scheduler,
daemon, deployment system, or self-triggering retrain loop. The local CLIs model
the steps that a production orchestrator would run, while keeping the challenge
surface focused on the registry contract, gate logic, and serving handoff.

_Walkthrough video: **<add Loom/Drive/YouTube link here>**_

---

## What changed from the starter, and why

| Starter (status quo) | This slice | Why |
|---|---|---|
| `train.py` overwrites `models/model.pkl` | `train_candidate.py` writes a **candidate bundle**; champion untouched | Training must not silently change production |
| `promote.py` compares **in-sample accuracy on v1** | `run_gate.py` applies a **business-risk gate** on a clean v2 holdout | Accuracy on training data hides the cost of blocking real applicants |
| `predict.py` hardcodes `THRESHOLD = 0.5` | reads threshold from the **active bundle metadata** | Serving policy belongs with the model, not in code |
| `registry.json` = partial active pointer; `simulate_production.py` bypasses it | lightweight **index**: active + candidate status + bundle paths | Need one source of truth for active artifact, candidate state, and evidence paths |
| `predictions.csv` / `feedback.csv` unused | **blind feedback quality panel** consumes them | Feedback is evidence, but it must earn its role |
| no tests | focused gate + feedback + activation tests | The gate is the piece to scrutinize |

The naive `train.py` / `promote.py` are left in place as the "before" reference.

---

## Setup

```bash
pyenv local 3.10.16          # or any Python 3.10
python -m pip install -e ".[dev]"   # installs numpy/pandas/scikit-learn + pytest
```

## Run the manual flow

```bash
# 1. Train + register a challenger. Writes models/candidates/<version>/ and adds a
#    registry candidate. models/model.pkl and the active pointer are NOT touched.
python train_candidate.py --version-prefix challenger

# 2. Gate it: re-score champion + challenger on the same v2 holdout, apply the
#    business gate, write gate_report.json, set the candidate's status.
python run_gate.py \
  --version challenger_2026_06_24 \
  --evaluation-data data/applications_v2.csv
#   -> writes models/candidates/<version>/gate_report.json

# 3. Try to activate it. Only promotion_eligible candidates can move the pointer:
python activate.py --version challenger_2026_06_24

# 4. Serve with the active model (reads artifact + threshold from the registry):
python predict.py

# 5. Tests
python -m pytest -q
```

Generated bundles (`models/candidates/`) are gitignored; `registry.json` is
committed in its clean champion-only state and the demo run repopulates it.
Observed results from this dataset are documented separately in
`evidence/local_run_findings.md`.

---

## The promotion gate (the part to scrutinize)

`closed_loop_retraining/gate.py` is pure decision logic over metric dicts, so it is readable
and unit-testable. It asks "is the candidate **safely and meaningfully** better?",
not "is it a little better?". The checks are **ordered** — blocking too many
legit applicants is a hard reject before extra fraud catches are considered:

1. **Legit-applicant blocking limit** — the challenger may block at most 0.5
   percentage points more legit traffic, and at most 5 additional legit
   applicants, compared with the champion. Blocking legitimate applicants is the
   high-harm error in this domain, so it gates first. The raw count matters
   because on this near-separable data the rate moves one applicant at a time.
2. **Feedback-audit pause** — if production-visible feedback quality flags are
   raised, the report records the model metrics but keeps the champion until the
   feedback stream is audited.
3. **Extra fraud cases caught** — within the guardrails, require a meaningful
   increase in caught fraud before promotion; smaller gains are
   `TIE_KEEP_CHAMPION`. We do not churn production on small changes.

Decision is one of `REJECT` / `TIE_KEEP_CHAMPION` / `PROMOTION_ELIGIBLE`, each with
written reasons in `gate_report.json`.

The normal local run outcome is intentionally kept in `evidence/`, not in the
design notes. The gate policy is set in code first; `gate_report.json` records how
one candidate performed against that policy.

The local thresholds in `gate.py` are simple review knobs, not calibrated
production policy.

---

## Feedback: used, but not blindly trusted

`closed_loop_retraining/feedback.py` joins `predictions.csv` + `feedback.csv` (drops `unclear`,
maps `fraud→1` / `legit→0`) and runs a **blind** quality panel — it uses only
fields production would actually have (score, decision, verdict, coverage, unclear
rate, timestamps), never the hidden `applications_v2` labels.

On this data the panel sees:

- model block rate **3.58%**, but feedback fraud rate **7.93%** →
  `positive_rate_ratio` **2.21×**
- **51.7%** of fraud verdicts are on applications the model scored `< 0.10`
  (confident disagreement, far from the boundary)
- usable rows **1829 ≥ 500** → `volume_ready: true`

So the **fraud/recall stream is suspicious** and is **withheld from training and
from any recall-improvement claim** while unresolved, and routed to audit
(`feedback_training_used: false` in the manifest). **Volume is not quality** — the
volume check passes while quality still withholds the stream. The **legit/FPR**
stream stays usable as an over-blocking check that can *pause/block* a promotion.
**Feedback can never promote a candidate by itself.**

The panel also **routes** the disagreement: confident disagreement far from the
boundary is the label/process-noise signature (`labels_suspect`), even though real
covariate drift is present — the disagreement *location*, not drift, is the
dominant signal. It records the route and recommends audit; it does not claim to
prove who is wrong.

> Offline check (study only, **not** part of the running system): matching those
> 145 fraud verdicts back to the clean v2 labels shows 75 are actually legit — and
> they are exactly the 75 confident-disagreement rows. The curtain confirms the
> blind panel's call without the panel ever peeking.

---

## Bundles and registry

```
models/candidates/challenger_2026_06_24/
  model.joblib       # trained sklearn artifact
  manifest.json      # recipe: model type, hyperparameters, feature list,
                     # schema_version/preprocessor_version, split policy (+ its
                     # stratified-random limitation), data hash, threshold,
                     # feedback-training decision + documented merge path
  gate_report.json   # evaluation recipe, decision + reasons, raw TP/FP/TN/FN,
                     # FPR/recall, report-only segments, feedback-quality summary
registry.json        # lightweight index: active pointer (version, artifact,
                     # threshold) + candidates (status, manifest/report paths)
```

The registry stays small; the detailed truth lives in the bundle.

---

## How a candidate reaches serving

```
train_candidate.py        run_gate.py                 activate.py
   creates bundle  ─────▶  sets status:        ─────▶  ONLY if promotion_eligible:
   status=candidate        rejected /                  move active pointer to the
   (pointer unchanged)     tie_keep_champion /         bundle + record rollback
                           promotion_eligible          metadata (prev version/
                           (pointer unchanged)         artifact, gate report, ts)
```

- Training and gating **never** move the active pointer — only `activate.py` does,
  and only for a `promotion_eligible` candidate.
- **Rollback** (`activate.py --rollback`) is a pointer swap back to the previous
  bundle recorded at activation, restoring the model **and** its threshold.
  Rollback restores serving behavior; it does not undo decisions already made — a
  remediation queue is production work (Submission C), out of scope here.
- On this data nothing activates (every candidate ties), which is the correct
  outcome. The activation/rollback **mechanics** are proven in `test_activate.py`
  with a constructed eligible candidate, and the live CLI path
  (`activate → predict → rollback`) is shown in the walkthrough.

---

## Production monitoring notes

This slice does not build monitoring infrastructure. These are the concrete
signals I would wire up around this model in production:

- **Decision/block rate** (~3.4–3.6%). The champion blocks 3.58%; alert on a
  material shift either way — a jump means new over-blocking, a drop means missed
  fraud.
- **`is_vpn_or_proxy` slice FPR.** The v1→v2 drift roughly doubled legit VPN usage
  (6%→14% overall; ~5%→12% among legit). This is the slice most at risk of
  over-blocking legitimate remote/privacy-conscious applicants — watch its FPR
  specifically, not just aggregate.
- **Feedback-pipeline health.** Coverage (31.8%), unclear rate (4.0%), and label
  latency (median 17d, 7–30d range). Alert if coverage drops or latency rises —
  partial feedback failure is more dangerous than an outage because it looks like
  real data. The `positive_rate_ratio` / confident-disagreement signals are
  already degraded here, so the fraud/recall stream is on audit hold.
- **Feature drift.** `application_completion_seconds` already shows PSI **0.4**
  (mean 729s→1031s) — that feature has genuinely shifted and should be watched;
  the rest are stable (PSI < 0.01).
- **Score distribution.** Near-separable (scores pile at 0 and 1), so a KS test on
  the score distribution is a sensitive early-warning signal for model/feature
  breakage.

Promotion is anchored on the clean holdout, not these signals; feedback signals
can only **pause/block**, never promote.

---

## Deliberate simplifications from Submission C

Stated honestly so they can be defended rather than discovered:

- **Reference set = clean v2 holdout analog.** Not separately audited, curated, or
  refreshed on a cadence. Production needs a real, refreshed reference set.
- **Split = label-stratified random.** The synthetic CSVs have no applicant /
  employer / device / campaign / source / timestamp keys, so grouped/time-aware
  splitting isn't possible here; production needs it to prevent leakage.
- **Segments are report-only.** No product segments exist in the data; the report
  includes `is_vpn_or_proxy` as a local segment, but it is not a promotion
  blocker. Production would use region/source/reviewer-queue/employer segments.
- **No production watchlist or drift gate.** Decision-rate drift, score drift,
  PSI-style feature drift, shadow checks, and post-activation monitoring are
  called out in the design doc but intentionally kept out of this local slice.
- **Threshold fixed at 0.5** (no recalibration or per-model threshold selection);
  **calibration not computed**.
- **Decision-coupled feedback bias is not exercised** — the synthetic feedback is
  sampled at a flat ~40% independent of the model's decision, so it shows
  delayed/noisy feedback, not the production loop where the model shapes which
  labels arrive. Production mitigations: random audits, review bands, slice-level
  coverage monitoring, reference-set anchoring.
- **No automated closed-loop controller.** `train_candidate.py`, `run_gate.py`,
  and `activate.py` are explicit local steps. Production would add a scheduler,
  mature-label trigger policy, run state, approval policy, deployment/reload path,
  and post-activation monitoring.
- **Not built (documented in the design doc):** monitoring/alerting infra, shadow
  + canary rollout, feature store, remediation queue, experiment tracker.

---

## Tests (`python -m pytest -q` → 10 passed)

- **Gate** (`tests/test_gate.py`): higher-recall-but-FPR-breach → REJECT;
  tiny lift → TIE; clear lift within guardrails → PROMOTION_ELIGIBLE; feedback
  audit pause → TIE.
- **Feedback** (`tests/test_feedback.py`): volume passes while the suspicious
  fraud/recall stream is withheld; `unclear` dropped and labels mapped; confident
  disagreement routes to `labels_suspect`.
- **Activation** (`tests/test_activate.py`): only a promotion-eligible candidate
  moves the pointer; activation records rollback metadata; rollback restores the
  previous active bundle.
