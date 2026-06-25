#!/usr/bin/env bash
set -euo pipefail

PREFIX="${1:-demo_flow}"

if ! command -v jq >/dev/null 2>&1; then
  echo "demo_flow.sh requires jq. Install jq or run the Python commands manually." >&2
  exit 1
fi

section() {
  printf '\n%s\n%s\n%s\n' \
    "================================================================================" \
    "$1" \
    "================================================================================"
}

run() {
  printf '\n$ %s\n' "$*"
  "$@"
}

candidate_from_output() {
  sed -n "s/^Registered candidate '\([^']*\)'.*/\1/p" | tail -1
}

manifest_path() {
  printf 'models/candidates/%s/manifest.json' "$1"
}

gate_report_path() {
  printf 'models/candidates/%s/gate_report.json' "$1"
}

print_manifest_summary() {
  local version="$1"
  local manifest
  manifest="$(manifest_path "$version")"

  echo "Persisted candidate:   $version"
  echo "  manifest:            $manifest"
  echo "  bundle:              models/candidates/$version/model.joblib"
  echo "  rows:                $(jq -r '.training_snapshot.rows' "$manifest")"
  echo "  feedback rows added: $(jq -r '.training_snapshot.feedback_rows_added' "$manifest")"
  echo "  feedback status:     $(jq -r '.feedback_training.status' "$manifest")"
  echo "  sources:             $(jq -cr '.training_snapshot.sources' "$manifest")"
}

train_candidate_and_set_version() {
  local __version_var="$1"
  shift
  local output

  printf '\n$ python train_candidate.py'
  printf ' %q' "$@"
  printf '\n'

  output="$(python train_candidate.py "$@" 2>&1)"
  echo "$output"
  printf -v "$__version_var" '%s' "$(echo "$output" | candidate_from_output)"
}

echo "Local champion/challenger demo flow"
echo "This run uses the current working tree and will update registry.json."
echo "Candidate prefix: $PREFIX"

section "1. Strict feedback policy"
echo "Path covered: train_candidate -> feedback quality audit -> manifest"
train_candidate_and_set_version STRICT_VERSION \
  --version-prefix "${PREFIX}_strict" \
  --feedback-policy strict
print_manifest_summary "$STRICT_VERSION"

section "2. No base data, no feedback"
echo "Path covered: train_candidate -> refresh train split only -> manifest"
train_candidate_and_set_version REFRESH_ONLY_VERSION \
  --version-prefix "${PREFIX}_refresh_only" \
  --no-base-data \
  --no-feedback
print_manifest_summary "$REFRESH_ONLY_VERSION"

section "3. Train with feedback warnings"
echo "Path covered: train_candidate -> append usable feedback -> manifest"
train_candidate_and_set_version WARNING_VERSION \
  --version-prefix "${PREFIX}_warning" \
  --feedback-policy train-with-warnings
print_manifest_summary "$WARNING_VERSION"

section "4. Promotion gate"
echo "Path covered: run_gate -> holdout evaluation -> gate_report.json -> registry status"
run python run_gate.py --version "$WARNING_VERSION"
GATE_REPORT="$(gate_report_path "$WARNING_VERSION")"
echo "Persisted gate report: $GATE_REPORT"
echo "  decision:            $(jq -r '.decision' "$GATE_REPORT")"
echo "  fraud_catch_lift:    +$(jq -r '.fraud_catch_lift' "$GATE_REPORT")"
echo "  registry status:     $(jq -r --arg v "$WARNING_VERSION" '.candidates[] | select(.version == $v) | .status' registry.json)"
echo "  reasons:"
jq -r '.reasons[] | "    - " + .' "$GATE_REPORT"

section "5. Activation guard"
echo "Path covered: activate -> refuse unless registry status is promotion_eligible"
ACTIVE_BEFORE="$(jq -r '.active.version' registry.json)"
set +e
ACTIVATION_OUTPUT="$(python activate.py --version "$WARNING_VERSION" 2>&1)"
ACTIVATION_STATUS="$?"
set -e
echo "$ACTIVATION_OUTPUT"
if [[ "$ACTIVATION_STATUS" -eq 0 ]]; then
  echo "Expected activation to be refused, but it succeeded." >&2
  exit 1
fi
ACTIVE_AFTER="$(jq -r '.active.version' registry.json)"
if [[ "$ACTIVE_BEFORE" != "$ACTIVE_AFTER" ]]; then
  echo "Expected active pointer to remain unchanged." >&2
  exit 1
fi
echo "Activation refused as expected"
echo "  active before:       $ACTIVE_BEFORE"
echo "  active after:        $ACTIVE_AFTER"
echo "  refusal:             $ACTIVATION_OUTPUT"

section "Demo summary"
echo "  strict candidate:       $STRICT_VERSION"
echo "  no-feedback candidate:  $REFRESH_ONLY_VERSION"
echo "  warning candidate:      $WARNING_VERSION"
echo "  warning gate report:    $GATE_REPORT"
echo "  registry updated:       registry.json"
echo
echo "Expected result: candidates are registered and evaluated, but active remains v1"
echo "unless the gate marks a candidate promotion_eligible."
