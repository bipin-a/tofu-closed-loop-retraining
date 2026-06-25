# Closed-Loop Model Retraining Design

**Authored by:** Bipin Aasi  
**Date:** May 21, 2026

## Assumptions

- The model is a binary classifier behind an API. Its score gates a downstream decision through a threshold.
- The **business target** stays fixed across model versions, for example false-positive rate below `X%` or precision above `Y%`. The numeric threshold is an implementation detail and may be recalibrated per candidate to meet that same target.
- Feedback is delayed, incomplete, and decision-coupled: changing the model changes which records get reviewed and labeled.
- The starting point is an inherited manual train/upload flow, so this design optimizes for safe operation by a small team before ML platform sophistication.

Two terms matter throughout this design:

- **Positive label** means the action-triggering class, for example bot, risky, or block-worthy. **Negative label** means allow-worthy or legitimate.
- **Reference evaluation set** means a small audited holdout set used only to evaluate candidates. It is curated separately from the training corpus — records in the reference set must not appear in any train, validation, or test split — so it remains an independent anchor. It is the same idea some teams call a golden evaluation set, but it is not used for routine training.

## 1. System Design

**Core approach:** batch retraining with a champion/challenger promotion flow. This is not online learning.

In product terms, the loop answers one question: when the model makes a decision, did that decision later prove useful or harmful? Production predictions are logged, delayed feedback is joined back to those predictions, and mature labels are used to train a challenger model. The challenger only replaces the active model after it proves it can meet the same business risk target without creating new operational or customer-impact regressions.

The lightweight pieces each have a specific job: logs make decisions reproducible, scheduled jobs wait for mature labels, the registry stores model bundles, and config-based rollout switches the active bundle without redeploying application code.

### Inference Logging

Every production request gets a stable `prediction_id` and writes an append-only prediction log row:

- request/entity identifiers
- feature snapshot or feature reference
- score, threshold, and decision taken
- model version, schema version, and preprocessor version
- prediction timestamp

This log is the source of truth for reproducing historical decisions and comparing future candidates against the active model.

### Feedback Join And Label Construction

Feedback arrives later as `correct`, `incorrect`, or `unclear`. A scheduled join job matches feedback to predictions by `prediction_id` and applies a maturation window so fresh but incomplete labels do not dominate training. See supporting lifecycle diagram.

Feedback is decision-level, so the supervised label is derived rather than read directly. The mapping combines `decision_taken` with `correctness_feedback`: a correct block implies a positive/risky record; an incorrect block implies a negative/legitimate record.

- `block + correct => positive`
- `block + incorrect => negative`
- `allow + correct => negative`
- `allow + incorrect => positive`
- `unclear => excluded from primary training/evaluation`

These reconstructed labels feed the mature production training store. They do not automatically feed the reference set because production feedback is shaped by the active model, threshold, and review path.

### Feedback Quality Controls

Feedback is useful, but the system does not trust raw feedback blindly. Feedback
can influence retraining or promotion only after the pipeline has made its
limitations visible and applied quality controls.

The main failure modes and controls are:

| Feedback risk | Control |
|---|---|
| Delayed labels | Apply a maturation window before labels are eligible. |
| Incomplete coverage | Monitor label coverage and pause retraining if coverage drops materially. |
| Ambiguous labels | Exclude `unclear` from primary training and evaluation. |
| Small or unrepresentative sample | Require a minimum volume of new mature labels before retraining. |
| Noisy labels | Track label source, latency, unclear rate, and join-quality flags; audit samples when quality signals degrade. |
| Champion-shaped feedback | Keep the reference evaluation set separate and use mature production labels as a recent-production check, not as sole promotion proof. |
| Slice-specific bias | Evaluate critical slices separately and block promotion if protected slices regress. |
| Training/evaluation leakage | Exclude reference-set records from train, validation, calibration, and internal-test splits. |

This is the resilience principle: feedback closes the loop, but it passes through
maturity, coverage, quality, and bias checks before it can materially influence a
candidate.

The quality controls should be layered:

1. **Blind detect:** first use only production-available fields — prediction
   score, decision, feedback verdict, coverage, unclear rate, latency, score-band
   coverage, and disagreement patterns — to decide whether a feedback stream is
   healthy enough to use. This layer detects suspicious disagreement; it does not
   prove whether the label is wrong, the model is stale, or traffic has shifted.
   Do not require hidden ground truth to detect that the feedback pipeline looks
   suspicious.
2. **Audit diagnose:** if blind signals degrade, audit sampled records,
   reviewer/source metadata, ingestion joins, and multi-reviewer agreement to
   diagnose whether the issue is real model behavior or feedback-pipeline noise.
3. **Reference-set decide:** use the independent reference set as the promotion
   anchor. Quality-checked production feedback can block or pause promotion, but
   it is not the sole proof that a candidate is safe to promote.

The blind layer should not reduce all disagreement to one number. It should look
at where disagreement occurs and whether label-free drift is present:

- **Extreme confident disagreement with low drift:** label source, review process,
  or ingestion may be suspect. Withhold the stream from training while auditing.
- **Near-boundary disagreement or disagreement concentrated in a drifted slice:**
  the model may be stale or traffic may have shifted. Escalate as model/traffic
  suspect rather than treating the feedback as bad.
- **Rising positive feedback rate:** could be label noise, a real fraud surge, or
  a stale model. Use drift signals and audit to disambiguate.

Absolute score cutoffs should be treated carefully because they depend on
calibration. In production I would prefer score percentiles, score bands, or
calibration-aware bins for confident-disagreement checks.

The training role of feedback depends on those same checks:

- **Quality fails or is weak:** withhold the affected feedback stream from the
  primary training snapshot while unresolved, record the exclusion reason, and
  route it to audit.
- **Quality passes:** allow eligible mature feedback from that stream to feed the
  training snapshot only after leakage checks, duplicate checks, and explicit
  reference-set exclusion.

The promotion role of feedback depends on those checks:

- **Quality fails or is weak:** keep that stream out of the automated promotion
  decision while unresolved and report it as advisory evidence only.
- **Quality passes:** compare champion and challenger on the quality-checked
  feedback stream as a secondary negative safety check. Feedback can block or
  pause promotion if it shows a clear recent-production regression.
- **Never:** use feedback as the sole reason to promote a candidate. The
  reference evaluation set remains the promotion anchor.

### Reference Evaluation Set

To anchor promotion decisions, maintain a **reference evaluation set**: a small audited holdout, stratified across score bands, decisions, and important slices of traffic.

It is an evaluation control, not absolute ground truth. Refreshing it on a cadence keeps it close to current traffic, and keeping it out of routine tuning preserves its independence. I would size it for decision quality rather than volume: critical slices need usable confidence intervals, and direct tuning against the set should be avoided.

The reference set is also a product-risk control. It makes silent regressions visible, especially false positives that block legitimate users; for near-threshold cases, I would consider step-up authentication to make some false positives recoverable and observable.

### Retraining Trigger

A weekly scheduler checks whether training should run. The job executes only if at least one condition is true:

- `>= 500` new mature labels, or `>= 10%` growth in mature labeled data since the last run
- severe drift or performance alert
- planned schema, feature, or model-code change requiring validation

The `500` / `10%` rule is an operational default, not a universal constant. It avoids retraining on small, unrepresentative feedback slices while still triggering when the labeled corpus has materially changed.

Each run freezes a training snapshot from eligible mature labels and applies a versioned split policy before fitting. That policy should define the eligibility window, grouping or time boundaries that prevent leakage, stratification, and explicit exclusion of reference-set records.

Each run produces a candidate bundle: model weights, preprocessor version, schema version, calibrator/threshold config, training snapshot, split-policy version, and evaluation report.

Feature-driven model work uses the same path: version the schema/preprocessor, materialize a training snapshot, train a challenger, and evaluate it through the same reference-set, shadow, approval, and canary gates. A full feature store is not required for this scope; the key contract is that every prediction can be traced to the feature snapshot or feature version that produced it.

The path differs by whether the experimental feature is already being computed in production:

- **Feature already logged but unused by the active model.** The feature lives in the prediction-log snapshot historically. Once enough mature labels exist, a candidate using it can be trained without waiting for a new forward-logging window. The reference set may need new feature values backfilled for its records, but the challenger evaluation otherwise looks like any other retraining cycle.
- **Feature not yet logged in production.** Backfill over retained raw inputs and recompute the training snapshot (fast if raw inputs are kept, impossible if not), or forward-log the new feature alongside predictions until enough mature labels accumulate, then train. Forward-logging trades engineering time for calendar time.

In both cases, the closed loop only sees a candidate bundle with a `schema_version` and a way to materialize its features for evaluation. How those features got there — snapshot column, backfill job, forward-logged window, or feature store — is an implementation detail of the data pipeline, but it must be recorded well enough for training, reference evaluation, shadowing, and rollback to reproduce the same feature semantics.

### Evaluation, Promotion, And Rollback

The active model is the **champion**. Each candidate is a **challenger**.

Promotion flow:

1. Recalibrate the candidate threshold to hit the same business target as the active model.
2. Offline comparison on the same reference set and recent mature production labels.
3. Shadow mode on live traffic without affecting decisions.
4. Human approval.
5. Canary rollout, for example `5% -> 25% -> 100%`.
6. Full promotion by switching the active model pointer.

Training and evaluation jobs can write candidate artifacts and reports, but they cannot directly mutate the production active pointer. Pointer changes are owned by the release path after shadow, approval, and canary.

Shadow mode exists because offline evaluation compares models on known records. It catches live-only failures such as feature drift, schema mismatch, latency regressions, or a decision-rate shift before the candidate affects users.

Rollback is also a pointer change. Production reverts to the previous approved bundle, including weights, threshold, calibrator, schema, and preprocessor.

Rollback restores serving behavior quickly, but it does not undo downstream decisions already made by a defective candidate. Those require a separate remediation process.

## 2. Promotion Gate

A candidate is promoted only if it satisfies the same business target as the active model and is better on outcomes that matter at that target. This separates the product decision from the model implementation:

- **Business target:** the risk tolerance the product chooses, such as false-positive rate below `X%` or precision above `Y%`.
- **Threshold:** the numeric score cutoff used by a specific model to hit that target. Different models can use different thresholds.
- **Primary outcome:** once both models meet the same target, prefer the candidate that catches more true positives/risky records, or treat it as a statistical tie if the lift is too small to trust.

This prevents the team from promoting a candidate on model-centric metrics while silently changing the product's risk tolerance. Higher AUC does not mean the candidate is safer to ship: AUC measures ranking across thresholds, while production acts at one chosen business target.

Calibration is still important, but as a guardrail rather than the main reason to promote. If a score of `0.80` no longer behaves like roughly 80% risk, threshold-based decisions become unstable even if the model ranks records well.

Promotion requirements:

- **Business target:** the candidate must meet the same target as the active model, using its own recalibrated threshold. Reject it if it cannot meet that target on the reference set.
- **Primary outcome:** at that same target, the candidate should catch more true positives/risky records than the active model. Promote only when the lift is supported by comparing both models on the same records; otherwise treat it as a tie.
- **Calibration:** scores must remain reliable enough for thresholding, especially near the decision boundary. Reject or recalibrate if calibration error increases by more than `10%` relative on the reference set.
- **Slice guardrail:** critical traffic slices, such as segment, source, region, reviewer queue, or near-threshold records, must stay within risk tolerance. I would block promotion if any critical slice worsens by more than `2` percentage points on the same error rate protected by the business target.
- **Recent production check:** mature production labels are fresher but biased by current-model traffic. I would first run blind feedback quality checks using production-available fields, then audit if those signals degrade. If quality is weak, report recent labels as advisory-only. If quality passes, use them as secondary negative safety evidence, not as promotion proof: if the reference set passes but quality-checked recent labels show a material regression on current traffic, hold promotion and investigate.
- **Shadow/canary guardrails:** live serving must remain compatible and stable. I would reject or roll back if decision rate shifts by more than `20%` relative, p95 latency worsens by more than `20%` relative, or prediction errors exceed `1%` of requests.

### When Signals Disagree

- **Reference set vs production feedback:** the reference set anchors promotion because it is audited and less tied to the current model's decisions. Quality-checked production feedback can still block or pause promotion because it is fresh and may reveal current operational issues.
- **Aggregate gain vs slice regression:** reject if a critical slice breaches guardrails.
- **Better outcome vs worse calibration:** recalibrate and re-run evaluation before promotion.
- **Offline pass vs shadow drift:** pause and investigate feature/schema mismatch or traffic shift.
- **Statistical tie:** do not promote unless the active model is stale and all guardrails are clean.

## 3. Drift And Monitoring

Monitoring is split into label-free signals, which are available immediately, and label-dependent signals, which arrive only after feedback matures.

The seven signals below cover the main failure modes: upstream data changes, score distribution shifts, serving/logging breaks, feedback pipeline degradation, performance loss, calibration loss, and slice-specific harm. A **slice** means a meaningful segment of traffic, such as region, source, customer segment, reviewer queue, or near-threshold records.

The thresholds below are starting points, not permanent commitments. I would tune them against the first month of production behavior and the team's actual cost asymmetry between false positives and false negatives.

Three standard ML diagnostics appear below: **PSI** (population stability index) measures feature-distribution shift, a **KS test p-value** (Kolmogorov-Smirnov) flags score-distribution change, and **Brier score** measures whether predicted probabilities match observed outcomes.

<!-- page-break-before -->

**Table 2. Drift And Monitoring**

| Type | Signal | Threshold | Action |
|---|---|---|---|
| Label-free | Feature drift on critical inputs | `PSI > 0.2` warning; `> 0.3` severe | Investigate source changes; severe drift blocks promotion. |
| Label-free | Score / decision-rate drift | `KS p < 0.01` or decision rate shifts by `> 20%` relative | Check traffic/schema/threshold effects; pause rollout if unexplained. |
| Label-free | Operational / data quality health | Missing logs `> 0.1%`, prediction errors `> 1%`, null/invalid feature spikes, schema violations, duplicate `prediction_id`s, or p95 latency worsens by `> 20%` relative | Roll back release-caused serving changes; otherwise block promotion and fix data/logging first. |
| Label-dependent | Feedback-pipeline health | Label coverage drops by `> 30%` relative, median label latency rises by `> 50%` relative, or `unclear` rate doubles vs the last 4 weeks | Pause retraining; audit ingestion and review quality. |
| Label-dependent | Outcome at business target | True-positive capture drops by `> 5%` relative at the fixed target vs the last 4 weeks | Open incident; compare challenger backtests; consider rollback. |
| Label-dependent | Calibration on mature labels | Predicted probabilities no longer match observed outcomes; Brier score worsens by `> 15%` relative | Recalibrate or trigger candidate training. |
| Label-dependent | Traffic-slice degradation | Critical slice worsens `> 2` percentage points | Escalate; block promotion until investigated. |

If the active model is already serving under severe drift, I would open an incident, validate upstream data, compare decision-rate impact, and roll back only if the drift is tied to a recent serving/model change.

An unhealthy feedback pipeline — the row above breaches thresholds, or an audit finds ingestion/review defects — pauses retraining until it is fixed.

## 4. Ownership and Runbook

For a small team the design needs explicit role boundaries; otherwise everyone owns everything, which means no one does. Three roles cover this system:

- **ML / data engineer:** owns the prediction log, feedback-join job, retraining job, drift and monitoring jobs, and the candidate-bundle registry. Writes candidate bundles. Cannot mutate the active pointer.
- **Product or risk owner:** sets the business target, such as an FPR guardrail or precision floor, approves promotion at step 4 of the promotion flow, and decides when to refresh the reference set.
- **Serving owner / on-call:** owns the active pointer, the canary configuration, and incident response for drift or live failures. Executes promotion and rollback.

The separation is not bureaucratic — it is the mechanical reason "config-based rollout" is actually safe. Training and evaluation jobs have write access to the registry but not to the active pointer. The roles above mirror that boundary.

Runbook outline:

- **New candidate ready:** ML engineer pushes the bundle to the registry; eval pipeline runs offline comparison against the reference set and recent mature labels; shadow-mode comparison runs on live traffic; eval report posts to the product/risk owner.
- **Promotion approval:** product/risk owner reviews the report against the six promotion requirements; grants approval; serving owner promotes via canary (`5% -> 25% -> 100%`) and watches shadow/canary guardrails throughout.
- **Drift or monitoring alert:** on-call is paged; consults the action column in Table 2; if the action says "block promotion," any in-flight candidate is held; if it says "roll back," the serving owner reverts the active pointer; an incident is opened if remediation requires more than a config change.
- **Rollback:** serving owner flips the active pointer to the previous approved bundle; confirms decision rate, latency, and error rate return to baseline; opens a follow-up review for any decisions made under the defective candidate.
- **Feedback-pipeline alert:** ML engineer pauses the retraining trigger; audits feedback ingestion (volume, latency, unclear rate); resumes only after coverage returns to baseline.

## 5. Bootstrap — From Inherited Script to Closed Loop

The inherited manual flow keeps running unchanged while the closed loop is built around it. Phases are sequenced, not timed — the rate-limiter is mature label volume and reviewer audit time, not engineering hours.

1. Stand up the prediction log behind existing serving. Inherited training script unchanged.
2. Stand up the feedback table and join job with a maturation window. Hand-audit a stratified sample to seed the reference set.
3. Build the retraining job and the candidate registry. Dry-run promotion using the inherited model as both champion and challenger to shake out the harness without promotion risk.
4. Run the first real candidate through the full gate.
5. Tune operational defaults (`500` / `10%`, `2` percentage points, PSI thresholds, reference-set size, log retention) once enough real data has accumulated.

Rule: nothing touches the active pointer until the full promotion flow has been dry-run end-to-end on the current model. The first real candidate is the first thing that ever moves the pointer.

## 6. What I Would Validate First

- **Cost asymmetry:** the `2` percentage point slice guardrail is a starting point until the real product cost of false positives vs. false negatives is explicit.
- **Retraining cadence:** after a quarter, check whether `500` / `10%` fired too often, too rarely, or mostly on low-value label growth.
- **Reference-set size:** start small and stratified; resize once the first few candidate evaluations expose slices with weak confidence intervals.
- **Shadow-mode coverage:** after the first real promotion, review what shadow caught, what canary caught, and what escaped both.
- **Operating cost:** prediction-log storage dominates and scales with traffic. The largest recurring human cost is auditing the reference set, not compute. Pick log retention and feature-snapshot strategy after observing real volume.

## 7. Explicit Non-Choices

- **No online learning or per-label retraining.** Feedback is delayed, incomplete, and expensive to retrain on, so batch retraining with maturation windows is safer. Revisit if feedback latency drops to hours and retraining cost becomes negligible.
- **No accuracy- or AUC-only promotion.** The system acts at a threshold, so aggregate ranking metrics are insufficient. Revisit only if the downstream decision stops being threshold-based.
- **No free-floating threshold optimization.** The numeric threshold can change per candidate, but only to preserve the same business target. Revisit if the business explicitly chooses to make risk tolerance adaptive.
- **No propensity-weighted debiasing as the primary solution.** It can help, but verifying the propensity model without an external anchor becomes circular. Revisit if the reference set cannot be maintained at a useful cadence.
- **No heavy MLOps platform rebuild.** Append-only logs, scheduled jobs, a lightweight registry, and config-based rollout are enough for this scope. Revisit if more production models or shared feature pipelines make the lightweight path the bottleneck.
