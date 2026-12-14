#!/usr/bin/env bash
# Full reproducible analysis chain.
# Layout: FLUSIGHT_STUDY (default /workspace/study) holds hub/ (FluSight hub
# clone) and out/ (intermediates); figures go to FLUSIGHT_FIGS (default
# /workspace/out). Override either variable to run elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."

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
python3 code/vintage_sensitivity.py # real-time vintages (2024-26) & lag-2 sensitivity (if vintages staged)
python3 code/robustness_extra.py    # (h,d) disaggregation, null peak check, per-100k & log-WIS
python3 code/prose_diagnostics.py   # WIS shares, target-week bins, precedence overlap check
python3 code/leading_ed.py          # Leading-ED asymmetric upper-tail recalibration & ablations
python3 code/diag_fig.py            # three-panel diagnostic figure (figures/diag-three-checks.png)
python3 code/figs_manuscript.py figures/en  # all 7 manuscript figures in English

echo "done: tables in FLUSIGHT_STUDY/out, figures in figures/en and FLUSIGHT_FIGS"
