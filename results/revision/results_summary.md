# Revision experiments: results summary (step revision-experiments)

All numbers below are read from files in `repo/results/revision/` by `repo/code/make_results_summary.py`; each was produced by the script named in the provenance column. Settings: seed 20261214, B = 5,000 bootstrap draws, 2 threads, hub commit 2eb3924b, three complete seasons (2023-24 to 2025-26), 52 jurisdictions, 17,674 ensemble forecasts. Intervals are 95% percentile intervals. "week" = season x reference-week clusters (weeks resampled within season, jurisdictions kept together); "mbb b" = moving-block bootstrap over weeks within season, block length b; "authors" = the original season x jurisdiction cluster bootstrap re-run with B = 5,000. Sign convention: negative change = better than the original ensemble.

Run order and logs: `code/run_revision_experiments.sh`; `logs/experiments_progress.md`. Figures: `repo/figures/revision/fig_exp1..5_*.png` (made by `code/make_figures.py`).

Experiment labels: E1 = M2 (inference), E2 = M3/M6 (attribution, member models, lead-lag), E3 = M1 (specification risk, with m4/m5 ED floor and gate precision/recall), E4 = M4 (selection null), E5 = M5 (baselines).

## 1. Which original claims survived, weakened or failed

### Survived

- **Pooled gain of the focal rule.** Mean WIS change -2.95 [-5.00, -1.10] (season x week clusters), -2.95 [-5.95, -0.94] (block 4), -2.95 [-6.39, -0.77] (block 8); relative -4.5% [-7.0, -1.9]. The pooled interval excludes zero under every dependence-robust scheme, but is 2-3 times wider than the authors' -2.95 [-3.73, -2.23]. It also holds after dropping any single season (all three leave-one-season-out intervals are below zero, `exp1_loo.csv`) and after dropping the five largest states.
- **Direction of the effect across member models.** ED-accel + upper-tail lowers WIS for 65 of 71 qualifying models (median -3.2% [-4.7, -1.1]).
- **Back-looking location corrections trade pre-peak gains for post-peak losses.** The unconditional log-location shift changes WIS by +34.90 [+12.18, +61.48] pooled (all arms and stages in `exp1_arm_stats.csv`); the unconditional/ungated corrections remain harmful.
- **The upper-tail operator and a growth/acceleration gate carry most of the gain (as the review suggested), not the ED data in particular.** Telescoping decomposition of the focal gain (chain A, week clusters): upper-tail operator alone (any sign of b56) 33%, b56 > 0 3%, hospital growth > 0 and non-deceleration 45%, replacing the hospital trigger by the ED trigger 19%; the individual increments have wide intervals (`exp2_decomposition_share.csv`).
- **ED growth discriminates pre-peak from post-peak rows better than hospital growth** (ROC-AUC difference +0.110 [+0.058, +0.167], week clusters).
- **Epsilon is not critical for WIS.** Pooled change -2.95 [-5.00, -1.10] at 1e-3 vs -3.29 [-5.59, -1.22] at 1e-2 and -2.95 at 1e-4.
- **Descriptive diagnostics** (one-sided pre-peak miss, sign reversal after the peak) are unchanged: they are reproduced exactly by the rebuilt scoring table (previous step).

### Weakened

- **Size and meaning of the pre-peak deficit (coverage 0.504).** Causal nulls through the same retrospective labelling give pre-peak coverage 0.893 (random walk, calibrated width) and 0.948 (damped trend); at the ensemble's width 0.748 and 0.845; the hub baseline gives 0.321. So selection by the label alone explains only about 18% (random walk at ensemble width; CI -13% to 44%) of the ensemble's stable-minus-pre-peak tilt, and the old oracle null (pre-peak 0.922) is uninformative about this. But the deficit visible at the forecast origin is smaller than 0.504: among all rows with ED growth above 0.15 the ensemble covers 0.717 [0.651, 0.787] (n = 4944), and near nominal elsewhere. The pre-peak label overstates what a real-time user sees; the real-time deficit is concentrated in strata of strong growth.
- **Post-peak cost is not 'essentially flat'.** Post-peak WIS change is +2.3 [+0.3, +4.3] (week CI), i.e. a small but non-zero cost; the trigger fires on 16% of post-peak rows (E3).
- **Robustness to researcher choices ('threshold-free' fixed specification).** In the 384-specification grid of 384 specifications the focal rule ranks 67th in-sample (17% of specifications do better). Choosing the specification on two seasons and scoring on the third gives a pooled change of -2.19 [-5.67, +1.40] (week clusters), including a held-out 2025-26 change of +1.48; the grid was written after the three-season results were known, so the nested selection bounds rather than eliminates specification risk.
- **Superiority over simple alternatives.** The focal rule beats standard Gibbs-Candes ACI (best configuration aci_sym_pooled_g0.02: -0.81 [-1.64, -0.10]), but a covariate recalibration (OLS of the log residual on b56 and ED growth, upper-tail operator) has a larger point estimate, -4.81 [-8.12, -1.63]; minus focal -1.86 [-3.80, -0.01] (week) / -1.86 [-4.45, +0.62] (block 4): not distinguishable from the focal rule, with larger post-peak cost (+8.2 vs +2.3) and a loss in 2023-24 (-0.59).
- **Conclusions about asymmetric online adaptation (Sec. 5.1).** Standard symmetric ACI is roughly neutral after the peak (pooled -0.77 [-1.69, +0.04]), while the asymmetric (per-level) ACI at larger gamma inherits a post-peak cost (post-peak change +81.4 at gamma = 0.1). The paper's statement holds for asymmetric ACI but not for symmetric ACI.
- **Hospital/ED member-model transfer.** The ED trigger is not shown to be what generates transfer: the hospital-accel version improves 54/71 models (median -2.4%); models that declare ED data benefit less (-1.6% vs -3.4%), as expected if the benefit is complementarity.

### Failed

- **'Net gain significant in every season.'** Season x week clusters: 2023-24 -1.00 [-2.25, +0.02], 2024-25 -6.25 [-12.07, -1.40], 2025-26 -1.87 [-5.36, +0.30]; block 4: -1.00 [-2.58, -0.01], -6.25 [-14.82, -0.10], -1.87 [-5.61, +0.17]. 2024-25 is the only season clearly below zero (week and block-4 upper limits -1.40 and -0.10; block-8 upper limit +0.12); 2025-26 includes zero under every dependence-robust scheme, and 2023-24 is borderline (upper limit +0.02 for week clusters, -0.01 for block 4). 2024-25 contributes 67% of the total gain.
- **'The leading ED signal is indispensable' / 'both mechanisms are indispensable'.** ED minus hospital trigger (same upper-tail operator): -0.57 [-1.75, +0.56] (week), -0.57 [-1.60, +0.14] (block 4), -0.57 [-1.05, -0.09] (authors' scheme); 2024-25 +0.22 [-2.33, +2.58]. The difference is not distinguishable from zero under dependence-robust inference; only the authors' clustering excludes zero. With the symmetric operator the ED trigger is clearly better (-5.72 [-10.47, -1.62]), which is consistent with the ED trigger mainly limiting the post-peak penalty of symmetric shifts.
- **'ED leads hospital admissions by half a week to a week.'** On levels the correlation at lag 1 (0.9079) and 0 (0.9071) are tied (reproducing the authors), but on weekly log growth the correlation at lag 1 is lower than at lag 0 by 0.076 [-0.104, -0.049], and on detrended log series by 0.052 [-0.076, -0.021]; for the differenced and detrended series the best lag is zero in 80-88% of jurisdictions and never negative (`exp2_lead_lag_best_lag.csv`). ED and hospital series are contemporaneous at weekly resolution.
- **Out-of-development confirmation.** Only 9 reference weeks of 2026-27 exist in the pinned hub (2026-10-10 to 2026-12-05, 1560 forecasts, early and strong wave: median US admissions 10415 vs about 1,600-2,000 in earlier years over the same weeks). For the ensemble the focal rule changes mean WIS by +0.79 (+2.4%, 9-week cluster CI [+0.09, +1.68]), i.e. it did not help and cost a little; for the hub baseline it helped (-4.39, -6.3%). Nine highly dependent weeks are weak evidence either way, but the ensemble result does not support the claim.
- **Oracle-null conclusion 'selection explains less than one-fifteenth'.** The old null is an oracle forecaster and bounds nothing for causal forecasters (E4). The causal nulls give a selection share between 1% and 18% of the ensemble's tilt with intervals spanning zero, while the hub baseline's tilt is 139% of the ensemble's; the statement cannot be made as a single fraction.

### Not tested in this step

- Real-time vintage and 14-day-delay claims (Table 14A), the event-definition grid (m6) and per-100k/log-scale phase tables beyond those in `exp1_arm_stats.csv` were not re-run here; the 55 + 28 snapshots built in the previous step are not used by these experiments, which score against final truth and final ED data.
- Wild-bootstrap or cluster-robust alternatives beyond week clusters and moving blocks; conformal PID with a scorecaster (only standard ACI and the regression baselines were implemented).

## 2. Caveats that the manuscript must carry

- Only three seasons: season-level results are three descriptive replicates (27-30 week clusters each); week-cluster intervals can be anti-conservative with so few clusters per season.
- The 71 'qualifying' models contain FluSight-ensemble and FluSight-baseline (69 other models); cross-model numbers use the corrected scoring table (loader bug fixed in the previous step) and therefore differ from the saved Table 13A values. ED use is taken from free-text hub metadata (uses_ed flag; 4 qualifying models lack metadata).
- The specification grid (E3) was written by the revision team after the authors' three-season results were known; the nested selection is therefore a bound on selection error within the grid, not a clean out-of-sample test. The 2026-27 check is nine weeks of an early, intense wave (not a full season).
- QR baselines use a smoothed check loss (s = 0.02); coefficient differences to the exact LP solver on three sampled fits are at most 0.024. Regression baselines have a burn-in of a few weeks (minimum 300 training rows); the focal rule needs six residuals.
- Several stage arms in `exp1_arm_stats.csv` (e.g. online variants at larger gamma, additive/log shifts) are far from the focal rule and are listed for completeness with the same intervals.

## 3. Numbers with provenance

| # | Quantity | Value | Script | File |
|---|---|---|---|---|
| 1 | E1 focal rule: pooled change in mean WIS (65.16 -> 62.20); reproduces authors | -2.9535 | `code/exp1_inference.py` | `exp1_summary.json:checks_vs_authors` |
| 2 | E1 focal pooled change, 95% CI, authors season x jurisdiction | -2.95 [-3.73, -2.23] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=legacy)` |
| 3 | E1 focal pooled change, 95% CI, season x week clusters | -2.95 [-5.00, -1.10] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=week)` |
| 4 | E1 focal pooled change, 95% CI, pooled season-week clusters | -2.95 [-5.29, -1.06] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=week_flat)` |
| 5 | E1 focal pooled change, 95% CI, moving block 2 | -2.95 [-5.67, -0.91] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=mbb2)` |
| 6 | E1 focal pooled change, 95% CI, moving block 4 | -2.95 [-5.95, -0.94] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=mbb4)` |
| 7 | E1 focal pooled change, 95% CI, moving block 8 | -2.95 [-6.39, -0.77] | `code/exp1_inference.py` | `exp1_arm_stats.csv (arm=ed_accel_upper, scope=all, metric=d_wis, scheme=mbb8)` |
| 8 | E1 focal 2023-24 change, 95% CI, legacy | -1.00 [-1.49, -0.55] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2023-24, scheme=legacy)` |
| 9 | E1 focal 2023-24 change, 95% CI, week | -1.00 [-2.25, +0.02] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2023-24, scheme=week)` |
| 10 | E1 focal 2023-24 change, 95% CI, mbb4 | -1.00 [-2.58, -0.01] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2023-24, scheme=mbb4)` |
| 11 | E1 focal 2023-24 change, 95% CI, mbb8 | -1.00 [-2.49, -0.24] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2023-24, scheme=mbb8)` |
| 12 | E1 focal 2024-25 change, 95% CI, legacy | -6.25 [-8.15, -4.50] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2024-25, scheme=legacy)` |
| 13 | E1 focal 2024-25 change, 95% CI, week | -6.25 [-12.07, -1.40] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2024-25, scheme=week)` |
| 14 | E1 focal 2024-25 change, 95% CI, mbb4 | -6.25 [-14.82, -0.10] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2024-25, scheme=mbb4)` |
| 15 | E1 focal 2024-25 change, 95% CI, mbb8 | -6.25 [-16.39, +0.12] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2024-25, scheme=mbb8)` |
| 16 | E1 focal 2025-26 change, 95% CI, legacy | -1.87 [-2.55, -1.25] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2025-26, scheme=legacy)` |
| 17 | E1 focal 2025-26 change, 95% CI, week | -1.87 [-5.36, +0.30] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2025-26, scheme=week)` |
| 18 | E1 focal 2025-26 change, 95% CI, mbb4 | -1.87 [-5.61, +0.17] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2025-26, scheme=mbb4)` |
| 19 | E1 focal 2025-26 change, 95% CI, mbb8 | -1.87 [-5.18, +0.08] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=2025-26, scheme=mbb8)` |
| 20 | E1 focal relative WIS change %, season x week clusters | -4.5% [-7.0, -1.9] | `code/exp1_inference.py` | `exp1_arm_stats.csv (metric=rel_wis)` |
| 21 | E1 focal relative per-100k WIS change % | -4.0% [-6.5, -1.5] | `code/exp1_inference.py` | `exp1_arm_stats.csv (metric=rel_wis_per100k)` |
| 22 | E1 focal relative log-WIS change % | -2.2% [-3.4, -1.1] | `code/exp1_inference.py` | `exp1_arm_stats.csv (metric=rel_logwis)` |
| 23 | E1 focal turn_peak change in WIS, week CI | -21.6 [-34.4, -9.8] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:turn_peak)` |
| 24 | E1 focal turn_peak change in 95% coverage, week CI | +0.172 [+0.095, +0.246] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:turn_peak, metric=d_cov95)` |
| 25 | E1 focal post_peak change in WIS, week CI | +2.3 [+0.3, +4.3] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:post_peak)` |
| 26 | E1 focal post_peak change in 95% coverage, week CI | +0.007 [+0.001, +0.017] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:post_peak, metric=d_cov95)` |
| 27 | E1 focal stable change in WIS, week CI | -1.1 [-2.4, -0.2] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:stable)` |
| 28 | E1 focal stable change in 95% coverage, week CI | +0.011 [+0.004, +0.019] | `code/exp1_inference.py` | `exp1_arm_stats.csv (scope=phase:stable, metric=d_cov95)` |
| 29 | E1 share of the pooled gain from 2023-24 (week CI) | 11.9% [-0.3, 37.4] | `code/exp1_inference.py` | `exp1_season_share.csv` |
| 30 | E1 share of the pooled gain from 2024-25 (week CI) | 67.2% [29.2, 95.6] | `code/exp1_inference.py` | `exp1_season_share.csv` |
| 31 | E1 share of the pooled gain from 2025-26 (week CI) | 20.9% [-4.8, 55.5] | `code/exp1_inference.py` | `exp1_season_share.csv` |
| 32 | E1 equal-season-weight mean change (week CI) | -3.04 [-5.17, -1.13] | `code/exp1_inference.py` | `exp1_season_share.csv` |
| 33 | E1 per-jurisdiction-season skill (1 - WIS ratio), median [week CI], n cells 156 | 3.0% [0.1, 4.8] | `code/exp1_inference.py` | `exp1_skill_cells.csv` |
| 34 | E1 share of the 156 jurisdiction-seasons improved [week CI] | 81.4% [51.3, 84.6] | `code/exp1_inference.py` | `exp1_skill_cells.csv` |
| 35 | E1 focal pooled change after drop_season_2023-24 (week CI) | -4.02 [-7.14, -1.18] | `code/exp1_inference.py` | `exp1_loo.csv` |
| 36 | E1 focal pooled change after drop_season_2024-25 (week CI) | -1.42 [-3.19, -0.14] | `code/exp1_inference.py` | `exp1_loo.csv` |
| 37 | E1 focal pooled change after drop_season_2025-26 (week CI) | -3.49 [-6.35, -1.11] | `code/exp1_inference.py` | `exp1_loo.csv` |
| 38 | E1 focal pooled change after drop_top5_population_states (week CI) | -2.32 [-4.01, -0.86] | `code/exp1_inference.py` | `exp1_loo.csv` |
| 39 | E1 focal pooled change after drop_top5_gain_states (week CI) | -2.28 [-3.85, -0.87] | `code/exp1_inference.py` | `exp1_loo.csv` |
| 40 | E1 Hosp-accel + upper: pooled change, week CI / mbb4 CI / authors CI | -2.38 [-4.60, -0.46] / -2.38 [-5.28, -0.38] / -2.38 [-3.30, -1.59] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 41 | E1 Uncond. upper: pooled change, week CI / mbb4 CI / authors CI | -1.06 [-5.61, +3.35] / -1.06 [-7.58, +5.10] / -1.06 [-2.16, -0.10] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 42 | E1 ED-accel + sym.: pooled change, week CI / mbb4 CI / authors CI | -3.61 [-7.66, +0.14] / -3.61 [-9.00, +0.07] / -3.61 [-5.27, -2.10] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 43 | E1 ED-pos + upper: pooled change, week CI / mbb4 CI / authors CI | -3.07 [-6.30, +0.15] / -3.07 [-7.51, +0.07] / -3.07 [-4.09, -2.17] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 44 | E1 ED-LOSO + upper: pooled change, week CI / mbb4 CI / authors CI | -2.88 [-5.96, +0.12] / -2.88 [-6.99, +0.01] / -2.88 [-3.86, -1.99] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 45 | E1 Uncond. symmetric (log-shift): pooled change, week CI / mbb4 CI / authors CI | +34.90 [+12.18, +61.48] / +34.90 [+6.18, +80.28] / +34.90 [+27.86, +43.06] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 46 | E1 fixed-width additive shift: pooled change, week CI / mbb4 CI / authors CI | +11.60 [+3.38, +20.37] / +11.60 [-0.18, +28.62] / +11.60 [+8.38, +15.24] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 47 | E1 authors' ACI-style scale: pooled change, week CI / mbb4 CI / authors CI | -0.57 [-1.19, -0.05] / -0.57 [-1.64, +0.29] / -0.57 [-0.83, -0.35] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 48 | E1 causal scalar online scale g=.05: pooled change, week CI / mbb4 CI / authors CI | -0.74 [-1.69, +0.11] / -0.74 [-2.28, +0.68] / -0.74 [-1.07, -0.45] | `code/exp1_inference.py` | `exp1_arm_stats.csv; exp1_table12.csv` |
| 49 | E1 number of arms/stages with full intervals | 32 | `code/exp1_inference.py` | `exp1_arm_stats.csv` |
| 50 | E2 ED-accel minus Hosp-accel (both upper-tail), pooled, legacy | -0.57 [-1.05, -0.09] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 51 | E2 ED-accel minus Hosp-accel (both upper-tail), pooled, week | -0.57 [-1.75, +0.56] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 52 | E2 ED-accel minus Hosp-accel (both upper-tail), pooled, mbb2 | -0.57 [-1.59, +0.28] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 53 | E2 ED-accel minus Hosp-accel (both upper-tail), pooled, mbb4 | -0.57 [-1.60, +0.14] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 54 | E2 ED-accel minus Hosp-accel (both upper-tail), pooled, mbb8 | -0.57 [-1.55, +0.02] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 55 | E2 ED minus Hosp, 2023-24, week CI | -0.62 [-1.64, +0.40] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 56 | E2 ED minus Hosp, 2024-25, week CI | +0.22 [-2.33, +2.58] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 57 | E2 ED minus Hosp, 2025-26, week CI | -1.28 [-3.88, +0.82] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 58 | E2 ED minus Hosp, log WIS, week CI | -0.0012 [-0.0031, +0.0007] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 59 | E2 ED minus Hosp with symmetric operator (accel), week CI | -5.72 [-10.47, -1.62] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 60 | E2 ED-pos minus Hosp-pos (upper), week CI | -0.96 [-2.23, -0.09] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 61 | E2 chain A: 1 upper-tail operator, any sign of b56: increment, share of focal gain [week CI of share] | -0.975; 33% [-245, 146] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 62 | E2 chain A: 2 + require b56 > 0: increment, share of focal gain [week CI of share] | -0.085; 3% [-1, 8] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 63 | E2 chain A: 3 + hospital growth > 0 and non-decelerating: increment, share of focal gain [week CI of share] | -1.321; 45% [-63, 299] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 64 | E2 chain A: 4 hospital trigger replaced by ED trigger (ED increment): increment, share of focal gain [week CI of share] | -0.572; 19% [-21, 69] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 65 | E2 chain B: 3 + ED growth > 0: increment, share | -2.013; 68% [-18, 272] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 66 | E2 chain B: 4 + ED non-deceleration: increment, share | +0.120; -4% [-71, 110] | `code/exp2_attribution.py` | `exp2_decomposition_share.csv` |
| 67 | E2 LOCO focal: drop upper ramp (-> symmetric): change relative to the focal rule (week CI) | -0.66 [-2.86, +1.57] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 68 | E2 LOCO focal: drop b56>0 condition: change relative to the focal rule (week CI) | +0.11 [+0.02, +0.23] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 69 | E2 LOCO focal: drop non-deceleration (ED growth > 0 only): change relative to the focal rule (week CI) | -0.12 [-2.04, +1.92] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 70 | E2 LOCO focal: drop ED trigger (-> hospital accel): change relative to the focal rule (week CI) | +0.57 [-0.56, +1.75] | `code/exp2_attribution.py` | `exp2_contrasts.csv` |
| 71 | E2 qualifying models (>= 200 pre-peak subnational rows); includes ensemble and baseline | 71 (declare ED 10, not 57, metadata missing 4) | `code/exp2_attribution.py` | `exp2_summary.json` |
| 72 | E2 71 models, ED-accel + upper: median relative WIS change [CI of median], models improved | -3.21% [-4.71, -1.05]; 65/71 (92%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 73 | E2 71 models, Hosp-accel + upper: median relative WIS change [CI of median], models improved | -2.42% [-4.15, -0.27]; 54/71 (76%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 74 | E2 71 models, ED-accel + sym.: median relative WIS change [CI of median], models improved | -0.31% [-3.61, +3.48]; 38/71 (54%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 75 | E2 71 models, Hosp-accel + sym.: median relative WIS change [CI of median], models improved | +7.72% [+0.00, +15.82]; 9/71 (13%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 76 | E2 71 models, Uncond. upper: median relative WIS change [CI of median], models improved | +0.78% [-3.57, +5.74]; 32/71 (45%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 77 | E2 71 models, Uncond. sym.: median relative WIS change [CI of median], models improved | +59.66% [+28.65, +90.22]; 2/71 (3%) | `code/exp2_attribution.py` | `exp2_model_aggregate.csv; exp2_per_model.csv` |
| 78 | E2 ED-accel + upper, models with uses_ed=declare_ED: median change, improved | -1.65% [-3.65, +0.50]; 8/10 | `code/exp2_attribution.py` | `exp2_model_aggregate.csv` |
| 79 | E2 ED-accel + upper, models with uses_ed=no_ED: median change, improved | -3.42% [-5.05, -1.33]; 54/57 | `code/exp2_attribution.py` | `exp2_model_aggregate.csv` |
| 80 | E2 ED-accel + upper: median(declare ED) minus median(no ED), percentage points [CI] | +1.77 [+0.39, +3.80] | `code/exp2_attribution.py` | `exp2_model_aggregate.csv` |
| 81 | E2 per-model ED-trigger minus Hosp-trigger (upper), median pp [CI], models favouring ED | -0.73 [-1.93, +0.29]; 59/71 | `code/exp2_attribution.py` | `exp2_model_aggregate.csv` |
| 82 | E2 per-model ED minus Hosp trigger with symmetric operator, median pp [CI], models favouring ED | -8.25 [-13.43, -2.43]; 67/71 | `code/exp2_attribution.py` | `exp2_model_aggregate.csv` |
| 83 | E2 FluSight-baseline: ED-accel + upper relative WIS change [95% CI] | -6.86% [-10.52, -3.20] | `code/exp2_attribution.py` | `exp2_per_model.csv` |
| 84 | E2 FluSight-ensemble: ED-accel + upper relative WIS change [95% CI] | -4.53% [-7.08, -1.86] | `code/exp2_attribution.py` | `exp2_per_model.csv` |
| 85 | E2 lead-lag (levels_raw): corr at L=0 / L=1 (ED leads 1 wk); difference L1-L0 [block-bootstrap CI] | 0.9071 / 0.9079; +0.0008 [-0.0230, +0.0262] | `code/exp2_attribution.py` | `exp2_lead_lag.csv (window=full)` |
| 86 | E2 lead-lag (diff_log_growth): corr at L=0 / L=1 (ED leads 1 wk); difference L1-L0 [block-bootstrap CI] | 0.4449 / 0.3693; -0.0757 [-0.1036, -0.0488] | `code/exp2_attribution.py` | `exp2_lead_lag.csv (window=full)` |
| 87 | E2 lead-lag (detrended_log_ma9): corr at L=0 / L=1 (ED leads 1 wk); difference L1-L0 [block-bootstrap CI] | 0.5003 / 0.4482; -0.0521 [-0.0763, -0.0214] | `code/exp2_attribution.py` | `exp2_lead_lag.csv (window=full)` |
| 88 | E2 share of 51 jurisdictions where best lag has ED leading (levels_raw) | 55% (same week 45%, ED lags 0%) | `code/exp2_attribution.py` | `exp2_lead_lag_best_lag.csv` |
| 89 | E2 share of 51 jurisdictions where best lag has ED leading (diff_log_growth) | 18% (same week 82%, ED lags 0%) | `code/exp2_attribution.py` | `exp2_lead_lag_best_lag.csv` |
| 90 | E2 share of 51 jurisdictions where best lag has ED leading (detrended_log_ma9) | 12% (same week 88%, ED lags 0%) | `code/exp2_attribution.py` | `exp2_lead_lag_best_lag.csv` |
| 91 | E2 ROC-AUC turn_peak_vs_post_peak, hosp_g0 (week CI) | 0.636 [0.514, 0.745] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 92 | E2 ROC-AUC turn_peak_vs_post_peak, ed_ged0 (week CI) | 0.749 [0.624, 0.850] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 93 | E2 ROC-AUC turn_peak_vs_post_peak, ED minus hosp (common rows) (week CI) | 0.110 [0.058, 0.167] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 94 | E2 ROC-AUC turn_peak_vs_stable, hosp_g0 (week CI) | 0.779 [0.703, 0.838] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 95 | E2 ROC-AUC turn_peak_vs_stable, ed_ged0 (week CI) | 0.844 [0.770, 0.899] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 96 | E2 ROC-AUC turn_peak_vs_stable, ED minus hosp (common rows) (week CI) | 0.063 [0.029, 0.093] | `code/exp2_attribution.py` | `exp2_auc.csv` |
| 97 | E3 specifications in the grid | 384 | `code/exp3_spec_risk.py` | `exp3_grid_declaration.json` |
| 98 | E3 focal rule: pooled change and in-sample rank among the grid | -2.953; rank 67/384 | `code/exp3_spec_risk.py` | `exp3_summary.json:grid` |
| 99 | E3 best in-sample specification and its change | {"ramp": "sqrt", "gate": "ed_accel", "bpos": true, "eps": 0.01, "win": 56}: -3.763 | `code/exp3_spec_risk.py` | `exp3_summary.json:grid` |
| 100 | E3 grid: share of specs with negative pooled change / negative in all three seasons | 82% / 56% | `code/exp3_spec_risk.py` | `exp3_summary.json:grid` |
| 101 | E3 grid: pooled change quantiles (min, q25, median, q75, max) | -3.76, -2.72, -2.03, -1.16, +40.62 | `code/exp3_spec_risk.py` | `exp3_summary.json:grid` |
| 102 | E3 grid: share of specs better than the focal rule | 17% | `code/exp3_spec_risk.py` | `exp3_summary.json:grid` |
| 103 | E3 nested leave-one-season-out selection, pooled held-out change, week | -2.19 [-5.67, +1.40] | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv` |
| 104 | E3 nested leave-one-season-out selection, pooled held-out change, mbb4 | -2.19 [-6.26, +1.16] | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv` |
| 105 | E3 nested leave-one-season-out selection, pooled held-out change, legacy | -2.19 [-3.41, -1.01] | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv` |
| 106 | E3 held-out 2023-24: selected change (week CI); focal; best-in-hindsight | -0.99 [-3.05, +1.15]; -1.00; -1.25 | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv; exp3_summary.json:nested` |
| 107 | E3 held-out 2023-24: selected specification | {"ramp": "sqrt", "gate": "ed_or_hosp_accel", "bpos": true, "eps": 0.01, "win": 56} | `code/exp3_spec_risk.py` | `exp3_summary.json:nested` |
| 108 | E3 held-out 2024-25: selected change (week CI); focal; best-in-hindsight | -7.33 [-14.29, -1.59]; -6.25; -11.94 | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv; exp3_summary.json:nested` |
| 109 | E3 held-out 2024-25: selected specification | {"ramp": "sqrt", "gate": "ed_accel", "bpos": true, "eps": 0.0001, "win": 56} | `code/exp3_spec_risk.py` | `exp3_summary.json:nested` |
| 110 | E3 held-out 2025-26: selected change (week CI); focal; best-in-hindsight | +1.48 [-6.90, +10.64]; -1.87; -2.05 | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv; exp3_summary.json:nested` |
| 111 | E3 held-out 2025-26: selected specification | {"ramp": "full", "gate": "ed_accel", "bpos": true, "eps": 0.01, "win": 56} | `code/exp3_spec_risk.py` | `exp3_summary.json:nested` |
| 112 | E3 nested-selected minus focal (week CI) | +0.76 [-1.32, +3.33] | `code/exp3_spec_risk.py` | `exp3_nested_loso.csv` |
| 113 | E3 nested: relative WIS change % | -3.36% | `code/exp3_spec_risk.py` | `exp3_summary.json:nested` |
| 114 | E3 epsilon=0.0001: pooled change (week CI), trigger rate, pre-peak coverage; 2025-26 change | -2.95 [-4.99, -1.10]; 0.153; 0.673; -1.87 [-5.36, +0.28] | `code/exp3_spec_risk.py` | `exp3_eps_sensitivity.csv` |
| 115 | E3 epsilon=0.001: pooled change (week CI), trigger rate, pre-peak coverage; 2025-26 change | -2.95 [-5.00, -1.10]; 0.156; 0.675; -1.87 [-5.36, +0.30] | `code/exp3_spec_risk.py` | `exp3_eps_sensitivity.csv` |
| 116 | E3 epsilon=0.01: pooled change (week CI), trigger rate, pre-peak coverage; 2025-26 change | -3.29 [-5.59, -1.22]; 0.170; 0.690; -1.70 [-5.28, +0.60] | `code/exp3_spec_risk.py` | `exp3_eps_sensitivity.csv` |
| 117 | E3 off-season ED proportion, median over jurisdictions by month (Jun..Oct) | 6: 0.0010, 7: 0.0007, 8: 0.0007, 9: 0.0011, 10: 0.0021 | `code/exp3_spec_risk.py` | `exp3_offseason_ed_levels.csv` |
| 118 | E3 off-season (Jun-Sep) ED-accel firing rate and SD of ED growth, eps=0.0001 | 0.325; 0.430 | `code/exp3_spec_risk.py` | `exp3_offseason_trigger_by_eps.csv` |
| 119 | E3 off-season (Jun-Sep) ED-accel firing rate and SD of ED growth, eps=0.001 | 0.327; 0.183 | `code/exp3_spec_risk.py` | `exp3_offseason_trigger_by_eps.csv` |
| 120 | E3 off-season (Jun-Sep) ED-accel firing rate and SD of ED growth, eps=0.01 | 0.332; 0.042 | `code/exp3_spec_risk.py` | `exp3_offseason_trigger_by_eps.csv` |
| 121 | E3 gate "ED-accel & b56>0 (focal gate), eps=1e-3": pre-peak recall [week CI]; post-peak trigger; stable trigger; precision (base rate 0.079) | 0.472 [0.321, 0.602]; 0.162; 0.109; 0.240 [0.141, 0.328] | `code/exp3_spec_risk.py` | `exp3_gate_precision_recall.csv` |
| 122 | E3 gate "Hosp-accel & b56>0": pre-peak recall [week CI]; post-peak trigger; stable trigger; precision (base rate 0.079) | 0.473 [0.349, 0.581]; 0.279; 0.132; 0.199 [0.121, 0.273] | `code/exp3_spec_risk.py` | `exp3_gate_precision_recall.csv` |
| 123 | E3 gate "Hosp g0>0.20 (authors Table 9 gate)": pre-peak recall [week CI]; post-peak trigger; stable trigger; precision (base rate 0.079) | 0.653 [0.509, 0.757]; 0.437; 0.215; 0.169 [0.100, 0.238] | `code/exp3_spec_risk.py` | `exp3_gate_precision_recall.csv` |
| 124 | E3 focal gate: recall of realised upper misses; precision (base rate) | 0.387 [0.258, 0.505]; 0.254 (0.103) | `code/exp3_spec_risk.py` | `exp3_gate_precision_recall.csv` |
| 125 | E3 2026-27 out-of-development rows: reference weeks, jurisdictions, rows | 9 weeks (2026-10-10 to 2026-12-05), 52 jurisdictions, 1560 forecasts | `code/exp3_spec_risk.py` | `exp3_out_of_development_info.json` |
| 126 | E3 2026-27 FluSight-ensemble, focal ED-accel+upper: change in mean WIS [9-week cluster CI], triggered rows | +0.791 [+0.094, +1.676] (+2.4%); 355/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 127 | E3 2026-27 FluSight-ensemble, Hosp-accel+upper: change in mean WIS [9-week cluster CI], triggered rows | +0.992 [+0.299, +1.749] (+3.0%); 366/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 128 | E3 2026-27 FluSight-ensemble, uncond upper (b56>0): change in mean WIS [9-week cluster CI], triggered rows | +2.093 [+0.630, +3.727] (+6.2%); 738/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 129 | E3 2026-27 FluSight-baseline, focal ED-accel+upper: change in mean WIS [9-week cluster CI], triggered rows | -4.390 [-8.652, -1.457] (-6.3%); 462/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 130 | E3 2026-27 FluSight-baseline, Hosp-accel+upper: change in mean WIS [9-week cluster CI], triggered rows | -4.637 [-8.408, -1.745] (-6.7%); 469/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 131 | E3 2026-27 FluSight-baseline, uncond upper (b56>0): change in mean WIS [9-week cluster CI], triggered rows | -9.312 [-15.496, -3.916] (-13.4%); 916/1560 | `code/exp3_spec_risk.py` | `exp3_out_of_development.csv` |
| 132 | E3 US weekly flu admissions, Oct 7-Dec 5 median: 2023-24 / 2024-25 / 2025-26 / 2026-27 | 2010 / 1632 / 1572 / 10415 | `code/exp3_spec_risk.py` | `exp3_out_of_development_info.json` |
| 133 | E3 OOD pipeline reproduces the focal result on the development rows | -2.9535 | `code/exp3_spec_risk.py` | `exp3_out_of_development_info.json:check_b56_rebuild` |
| 134 | E4 FluSight-ensemble: pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.504 [0.394, 0.612] / 0.936 / 0.432 [0.325, 0.542] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 135 | E4 FluSight-baseline: pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.321 [0.242, 0.434] / 0.921 / 0.600 [0.488, 0.684] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 136 | E4 RW-log (causal): pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.893 [0.818, 0.964] / 0.936 / 0.043 [-0.030, 0.121] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 137 | E4 Damped-trend (causal): pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.948 [0.913, 0.980] / 0.951 / 0.003 [-0.032, 0.040] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 138 | E4 RW-log (width-matched to ensemble): pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.748 [0.619, 0.879] / 0.826 / 0.077 [-0.054, 0.206] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 139 | E4 Damped-trend (width-matched to ensemble): pre-peak coverage [week CI] / stable coverage / tilt (stable minus pre-peak) [CI] | 0.845 [0.741, 0.942] / 0.866 / 0.021 [-0.076, 0.127] | `code/exp4_selection_null.py` | `exp4_coverage_by_phase.csv; exp4_selection_tilt.csv` |
| 140 | E4 tilt of FluSight-baseline as a fraction of the ensemble tilt [CI] | 1.39 [1.14, 1.71] | `code/exp4_selection_null.py` | `exp4_selection_tilt_ratio.csv` |
| 141 | E4 tilt of RW-log (causal) as a fraction of the ensemble tilt [CI] | 0.10 [-0.08, 0.25] | `code/exp4_selection_null.py` | `exp4_selection_tilt_ratio.csv` |
| 142 | E4 tilt of Damped-trend (causal) as a fraction of the ensemble tilt [CI] | 0.01 [-0.08, 0.08] | `code/exp4_selection_null.py` | `exp4_selection_tilt_ratio.csv` |
| 143 | E4 tilt of RW-log (width-matched to ensemble) as a fraction of the ensemble tilt [CI] | 0.18 [-0.13, 0.44] | `code/exp4_selection_null.py` | `exp4_selection_tilt_ratio.csv` |
| 144 | E4 tilt of Damped-trend (width-matched to ensemble) as a fraction of the ensemble tilt [CI] | 0.05 [-0.20, 0.26] | `code/exp4_selection_null.py` | `exp4_selection_tilt_ratio.csv` |
| 145 | E4 authors' oracle null re-run: pre-peak coverage mean (sd), above-bound share, post-peak, stable | 0.922 (0.010); 0.074; 0.950; 0.956 | `code/exp4_selection_null.py` | `exp4_summary.json:oracle_null_authors` |
| 146 | E4 width-matching lambda by horizon (RW-log; damped trend) | [0.76, 0.77, 0.73, 0.69]; [0.73, 0.76, 0.74, 0.72] | `code/exp4_selection_null.py` | `exp4_summary.json` |
| 147 | E4 ensemble, ED_growth_ged0 (-0.05,0.05]: n, share pre-peak-labelled, coverage all rows [week CI], pre-peak rows, non-pre-peak rows | 2132, 0.055, 0.930 [0.887, 0.962], 0.492, 0.956 | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 148 | E4 ensemble, ED_growth_ged0 >0.15: n, share pre-peak-labelled, coverage all rows [week CI], pre-peak rows, non-pre-peak rows | 4944, 0.197, 0.717 [0.651, 0.787], 0.483, 0.774 | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 149 | E4 ensemble, hospital_growth_g0 (-0.05,0.05]: n, share pre-peak-labelled, coverage all rows [week CI], pre-peak rows, non-pre-peak rows | 1812, 0.059, 0.916 [0.880, 0.946], 0.607, 0.935 | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 150 | E4 ensemble, hospital_growth_g0 >0.15: n, share pre-peak-labelled, coverage all rows [week CI], pre-peak rows, non-pre-peak rows | 6060, 0.162, 0.761 [0.702, 0.824], 0.487, 0.815 | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 151 | E4 ensemble, forecast-implied growth >0.15/wk: n, coverage all rows [CI], pre-peak rows | 2107, 0.765 [0.687, 0.846], 0.509 | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 152 | E4 RW-log (ensemble width), ED growth >0.15: coverage all rows [CI] | 0.768 [0.702, 0.837] | `code/exp4_selection_null.py` | `exp4_origin_observable_strata.csv` |
| 153 | E4 ensemble rank of pre-peak coverage among 71 models (1 = lowest); model quantiles min/q25/med/q75/max | 40; 0.000, 0.327, 0.480, 0.614, 0.862 | `code/exp4_selection_null.py` | `exp4_summary.json` |
| 154 | E5 gamma grid | [0.005, 0.01, 0.02, 0.05, 0.1] | `code/exp5_baselines.py` | `exp5_declaration_and_checks.json` |
| 155 | E5 aci_sym_series_nested: pooled change (week CI); pre-peak; post-peak | -0.77 [-1.69, +0.04]; -11.9; +0.4 [-1.4, +2.2] | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 156 | E5 aci_sym_pooled_nested: pooled change (week CI); pre-peak; post-peak | -0.71 [-1.55, +0.02]; -11.3; +0.1 [-1.7, +1.8] | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 157 | E5 aci_asym_series_nested: pooled change (week CI); pre-peak; post-peak | -0.33 [-2.07, +1.40]; -19.1; +8.9 [+2.6, +15.2] | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 158 | E5 aci_asym_pooled_nested: pooled change (week CI); pre-peak; post-peak | -0.30 [-1.84, +1.20]; -17.5; +8.3 [+2.8, +13.5] | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 159 | E5 best in-sample ACI configuration: pooled change (week CI); authors CI | aci_sym_pooled_g0.02: -0.81 [-1.64, -0.10]; -0.81 [-1.08, -0.57] | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 160 | E5 OLS b56 + upper: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | -0.50 [-2.12, +1.00] / -0.50 [-2.90, +1.64]; +9.5; +2.46 [+0.89, +4.11] / +2.46 [+1.11, +4.83] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 161 | E5 OLS b56 + hosp growth + upper: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | -1.78 [-3.59, -0.01] / -1.78 [-4.58, +0.61]; +9.4; +1.17 [-0.25, +2.55] / +1.17 [-0.12, +3.00] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 162 | E5 OLS b56 + ED growth + upper: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | -4.81 [-8.12, -1.63] / -4.81 [-9.90, -0.84]; +8.2; -1.86 [-3.80, -0.01] / -1.86 [-4.45, +0.62] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 163 | E5 OLS b56 + ED growth, symmetric: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | -2.95 [-13.54, +9.90] / -2.95 [-14.14, +10.10]; +57.0; +0.00 [-9.60, +11.98] / +0.00 [-9.64, +13.20] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 164 | E5 QR b56: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | +3.67 [-2.95, +10.72] / +3.67 [-5.37, +14.27]; +63.6; +6.62 [+0.95, +12.81] / +6.62 [-0.78, +16.52] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 165 | E5 QR b56 + hosp growth: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | +0.85 [-6.03, +8.74] / +0.85 [-8.56, +11.31]; +65.1; +3.80 [-2.13, +10.86] / +3.80 [-3.84, +13.85] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 166 | E5 QR b56 + ED growth: pooled change (week CI / mbb4 CI); post-peak change; minus focal (week CI / mbb4 CI) | -4.10 [-13.77, +7.29] / -4.10 [-15.01, +7.49]; +53.7; -1.15 [-9.72, +9.41] / -1.15 [-10.38, +10.26] | `code/exp5_baselines.py` | `exp5_arm_stats.csv; exp5_arm_minus_focal.csv` |
| 167 | E5 OLS b56 + ED + upper per season (2023-24 / 2024-25 / 2025-26) | -0.59 / -11.13 / -3.24 | `code/exp5_baselines.py` | `exp5_arm_stats.csv` |
| 168 | E5 QR smoothed-loss solution vs exact LP: max abs coefficient difference over checked fits | 0.024 | `code/exp5_baselines.py` | `exp5_declaration_and_checks.json:qr_exact_check` |
| 169 | E5 hospital-accel + upper minus focal (week CI) | +0.57 [-0.56, +1.75] | `code/exp5_baselines.py` | `exp5_arm_minus_focal.csv` |

## 4. Files produced

`repo/results/revision/`: `exp1_arm_stats.csv`, `exp1_loo.csv`, `exp1_rowscores_ensemble.parquet`, `exp1_season_share.csv`, `exp1_skill_cells.csv`, `exp1_summary.json`, `exp1_table12.csv`, `exp2_arm_phase_means.csv`, `exp2_auc.csv`, `exp2_contrasts.csv`, `exp2_decomposition_share.csv`, `exp2_ed_vs_hosp_cell_skill.csv`, `exp2_lead_lag.csv`, `exp2_lead_lag_best_lag.csv`, `exp2_model_aggregate.csv`, `exp2_per_model.csv`, `exp2_summary.json`, `exp3_eps_sensitivity.csv`, `exp3_gate_precision_recall.csv`, `exp3_grid_declaration.json`, `exp3_grid_results.csv`, `exp3_grid_top10.csv`, `exp3_nested_loso.csv`, `exp3_offseason_ed_levels.csv`, `exp3_offseason_trigger_by_eps.csv`, `exp3_out_of_development.csv`, `exp3_out_of_development_info.json`, `exp3_summary.json`, `exp4_all_models_prepeak_coverage.csv`, `exp4_coverage_by_phase.csv`, `exp4_damped_trend_params.csv`, `exp4_ed_growth_threshold_coverage.csv`, `exp4_lambda_curve.csv`, `exp4_origin_observable_strata.csv`, `exp4_selection_tilt.csv`, `exp4_selection_tilt_ratio.csv`, `exp4_summary.json`, `exp5_arm_minus_focal.csv`, `exp5_arm_stats.csv`, `exp5_declaration_and_checks.json`, `exp5_phase_means.csv`, `exp5_rowscores_ensemble.parquet`, `exp5_summary.json`.

Figures: `fig_exp1_ablation_intervals.png`, `fig_exp2_attribution_leadlag.png`, `fig_exp3_specification_risk.png`, `fig_exp4_selection_null.png`, `fig_exp5_baselines.png`.