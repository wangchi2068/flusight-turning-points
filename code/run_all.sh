#!/usr/bin/env bash
# Full reproducible analysis chain.
#
#   export FLUSIGHT_STUDY=$PWD/study       # workspace: hub/ (hub clone), out/ (intermediates), vintages*/ (snapshots)
#   bash code/run_all.sh                   # everything (downloads about 2 GB on the first run)
#   bash code/run_all.sh smoke             # ensemble-only smoke test (about 5 s once the hub is fetched)
#
# Optional: FLUSIGHT_FIGS (default $FLUSIGHT_STUDY/figs), FIG_OUT (manuscript figures, default figures/en),
# SKIP_FETCH=1 (do not touch the network; hub and snapshots must already exist).
# Every step fails loudly: a missing hub file or snapshot stops the run (set -e), nothing is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FLUSIGHT_STUDY:?set FLUSIGHT_STUDY to the study workspace (see README, Reproducing)}"
STUDY="$FLUSIGHT_STUDY"
FIG_OUT="${FIG_OUT:-figures/en}"
mkdir -p "$STUDY/out"

if [ "${SKIP_FETCH:-0}" != "1" ]; then
python3 code/fetch_hub.py "$STUDY/hub"                   # pinned hub commit: submissions, target data, full history
fi
python3 code/smoke_test.py "$STUDY/hub"                  # ensemble-only headline numbers (fails if they change)
if [ "${1:-}" = "smoke" ]; then exit 0; fi

python3 code/build_vintages.py "$STUDY/hub" "$STUDY"     # 55 hospital + 28 ED historical snapshots from the hub git log

python3 code/pass1.py               # score all quantile forecasts
python3 code/events.py              # peaks and troughs from the truth series
python3 code/phase.py               # base phase labels
python3 code/recal.py               # causal-window recalibration + four arms
python3 code/rev_prep.py            # b over 14/28/56 days, per-horizon b_h
python3 code/rev_score.py           # shifts, log-location, legacy ACI, four phases
python3 code/rev_summary.py         # cluster bootstrap, cross-model, frontier
python3 code/rev2_extra.py          # decomposition, lag-1 growth bins, season/horizon tables
python3 code/rev2_lambda.py         # log-scale components and fixed-centre lambda profile
python3 code/gate.py                # causal lag-1 growth gate, Tables 8-11, diag3_A, ablations
python3 code/sensitivity.py         # calibration window 14/28/56 days, per-horizon, season table
python3 code/us_series.py           # US national series scored on its own peak labels
python3 code/event_sensitivity.py   # 25%/6-week event definition and 2026-27 partial season
python3 code/causal_aci.py          # causal online scale, add_quant, and shared-h0 control
python3 code/table4.py              # Table 4 under one seed (B=10,000)
python3 code/causal_aci_tables.py   # online-scale & add_quant tables and B=10,000 intervals
python3 code/vintage_sensitivity.py # real-time vintages (2024-26) & lag-2 sensitivity (requires the snapshots above)
python3 code/robustness_extra.py    # (h,d) disaggregation, null peak check, per-100k & log-WIS
python3 code/prose_diagnostics.py   # WIS shares, target-week bins, precedence overlap check
python3 code/aci2.py               # legacy scale-tracker table kept in results/ (aci2.csv)
python3 code/rev3_boot.py           # cluster-bootstrap intervals for the tracker arms (rev3_boot.json)
python3 code/infer.py               # phase-blind recentering summary (per_model.csv)
python3 code/leading_ed.py          # Leading-ED asymmetric upper-tail recalibration & ablations (requires the snapshots)
python3 code/diag_fig.py            # three-panel diagnostic figure
python3 code/figs_manuscript.py "$FIG_OUT"   # all manuscript figures in English

# compact all-model scoring table and its verification against the manuscript numbers
python3 code/build_model_metadata.py "$STUDY/hub" "$STUDY/out/model_metadata.csv"   # declared data inputs per model (ED use)
python3 code/build_forecast_table.py "$STUDY/hub" "$STUDY/out"
python3 code/build_scoring_table.py "$STUDY/hub" "$STUDY/out"
python3 code/qa_hub_data.py "$STUDY/hub" "$STUDY/out" "$STUDY/out/data_qa.json"
python3 code/verify_scoring_table.py "$STUDY/hub" "$STUDY/out" results "$STUDY/out/data_checks.json"
python3 code/compare_results.py results "$STUDY/out" "$STUDY/out/results_regeneration_compare.json"   # summary comparison vs saved files

echo "done: tables in $STUDY/out, figures in $FIG_OUT and ${FLUSIGHT_FIGS:-$STUDY/figs}"
