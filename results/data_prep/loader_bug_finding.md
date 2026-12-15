# Finding: the original cross-model table silently dropped low-FIPS states for some models

Source: `analysis/per_model_vs_authors.csv` (my scoring table vs `results/rev_per_model.csv`, pre-peak rows, 52 jurisdictions, 3 seasons).

- 57 of the 71 models in the authors' per-model table are reproduced exactly (same n, WIS and coverage to 1e-6 / 1e-9).
- 14 differ, and in all 14 my table has MORE rows. Cause (verified by prediction = observation for each of the 12 CSV models):
  `score.extract_file` read submissions with `pd.read_csv(...)` without `dtype={'location': str}`. A file that contains no
  `US` row is parsed as integers, so FIPS codes "01","02","04","05","06","08","09" become "1","2","4","5","6","8","9",
  fail to match the truth locations and are dropped by `dropna(subset=['y'])`.
  Predicted vs observed extra pre-peak rows: Gatech-ensemble_point 57/57, Gatech-ensemble_prob 141/141, Google_SAI-FluEns 90/90,
  JHU_CSSE-CSSE_Ensemble 1/1, LUcompUncertLab-chimera 1/1, NEU_ISI-FluBcast 10/10, NIH-Flu_ARIMA 3/3, Stevens-GBR 6/6,
  UGuelph-CompositeCurve 3/3, UVAFluX-CESGCN 60/60, cfa-flumech 3/3, cfarenewal-cfaepimlight 3/3.
- Two further models (UMass-trends_ensemble: 502 -> 1,399 rows; fjordhest-ensemble: 541 -> 868) have later weeks stored as
  parquet (119 parquet files in the hub), which the authors' `glob('*.csv')` never read.
- The FluSight-ensemble and FluSight-baseline results are unaffected (their files contain `US`, 85 CSV files each in the three seasons).
- Consequence: Fig. 7 / Table 13A (cross-model results, 71 models) must be recomputed from the corrected loader; the numbers of
  these 14 models in the submitted manuscript are not the numbers of the full 52-jurisdiction panel.
- Fixed in the revision copy: `score.py` (dtype=str, parquet), `pass1.py` (uses `hub_io.list_submissions`, errors propagate).

## Addendum: four more models are affected through their residual windows (attribution verified)

Four models have the same pre-peak row count as in the authors' table but a different log-location WIS
(CFA_Pyrenew-Pyrenew_H_Flu, CMU-TimeSeries, ISU_NiemiLab-SIR, VTSanghani-PRIME): the dropped low-FIPS rows of files without
a US row shorten the 56-day residual windows of those locations. Emulating the original loader on the corrected scoring table
(`analysis/verify_loader_bug_attribution.py`, output `analysis/loader_bug_attribution.csv`) reproduces the authors' saved
`wis_ls` to floating-point precision for these 4 models, for Gatech-ensemble_prob (n changed) and for FluSight-ensemble
(nothing dropped, 165.4333 in both). So 18 of the 71 models are affected (14 with changed n, 4 through b56), 53 are not.

Effect on the cross-model summary (`results/rev_summary.json`, per_model block, saved -> regenerated with the fixed loader):
log-location improves WIS for 52 -> 51 of 71 models; median WIS change -14.23 % -> -10.63 %; fixed-width (additive) shift median
-14.63 % -> -15.40 % (68 of 71 improved in both); coverage improved for 67 of 71 in both. The manuscript quotes the saved values
(`paper-6.tex` Table `tab:sens`A, line 724: "52 of 71 ... -14.2").
Diagnostic script for the row comparison: `analysis/diag_loader_bug_models.py`.
