#!/usr/bin/env bash
# Full analysis chain, in the order reported in the manuscript appendix.
# Layout: FLUSIGHT_STUDY (default /workspace/study) holds hub/ (FluSight hub
# clone) and out/ (intermediates); figures go to FLUSIGHT_FIGS (default
# /workspace/out). Override either variable to run elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 code/pass1.py        # score all quantile forecasts
python3 code/events.py       # peaks and troughs from the truth series
python3 code/phase.py        # base phase labels
python3 code/recal.py        # causal-window recalibration + four arms
python3 code/rev_prep.py     # b over 14/28/56 days, per-horizon b_h
python3 code/rev_score.py    # shifts, log-location, ACI, four phases
python3 code/rev_summary.py  # cluster bootstrap, cross-model, frontier
python3 code/aci2.py         # per-horizon online scale, row-level scores
python3 code/rev2_extra.py   # decomposition, ACI sweep, growth gate, season/horizon tables
python3 code/rev2_lambda.py  # log-scale components and fixed-centre lambda profile
python3 code/rev3_boot.py     # bootstrap for the legacy ACI variant and the multiplicative arm
python3 code/gate.py          # growth gate: threshold sweep, per-season table, leave-one-season-out
python3 code/sensitivity.py   # calibration window 14/28/56 days, per-horizon shift (Table 6)
python3 code/us_series.py     # US national series scored on its own peak labels
python3 code/event_sensitivity.py  # 25%/6-week event definition and the 2026-27 partial season
python3 code/causal_aci.py    # causal online scale: nine configurations, shared-h0 control
python3 code/table4.py          # Table 4 with one seed, B=10,000
python3 code/causal_aci_tables.py  # online-scale tables 2A/2B/4/5/7 and their bootstrap intervals
python3 code/diag_fig.py     # three-panel diagnostic
python3 code/figs.py         # figure 1
python3 code/rev_figs.py     # figures 2, 4, 6, 7
python3 code/rev3_figs.py    # figures 3, 5

python3 code/figs_manuscript.py figures/en  # figures 1-7 in English (causal online-scale arm)

echo "done: figures in /workspace/out, tables in study/out"
