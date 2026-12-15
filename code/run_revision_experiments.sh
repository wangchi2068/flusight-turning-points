#!/usr/bin/env bash
# Runs the five revision experiments in priority order (M2, M3/M6, M1, M4, M5), then figures and the summary.
# Needs the study workspace built by the data-preparation step (scoring table, hub checkout); 2 threads, seed 20261214, B = 5000.
set -euo pipefail
cd "$(dirname "$0")"
: "${FLUSIGHT_STUDY:?set FLUSIGHT_STUDY to the study workspace (e.g. $PWD/../study)}"
for s in exp1_inference exp2_attribution exp3_spec_risk exp4_selection_null exp5_baselines make_figures make_results_summary; do
  echo "== $s"; python3 "$s.py"
done
