# Turning-point coverage deficits in influenza hospital-admission forecasts

Analysis code, figures and materials for the manuscript *Turning-point coverage deficits in influenza hospital-admission forecasts: location, width, lag and leading-indicator recalibration*.

The study asks where the coverage of the FluSight ensemble goes when an epidemic turns, why lagging recalibration collides with a post-peak ceiling, and how to fix it causally. Using 668,633 scored forecasts from 52 US subnational jurisdictions (50 states, DC, and Puerto Rico) over three complete seasons (180 events; 183 across all 53 jurisdictions, the extra 3 peaks belonging to the US national series), it separates a one-sided location error from a width error, shows why lagging hospital growth gates fail cross-season transfer, and introduces **Leading-ED Asymmetric Upper-Tail Recalibration** (`ED-accel + upper-tail`) using CDC NSSP emergency-department influenza visits (`target-ed-visits-prop.csv`) to achieve statistically significant all-phase WIS reductions across every individual season.

## What is here

```
code/          analysis scripts (research code, not a packaged library)
report/        Chinese analysis report synced to final submission numbers
manuscript/    final manuscript LaTeX source (paper-6.tex) and compiled PDF (paper-6.pdf)
patches/       pre-submission corrections (applied) and verified reference identifier list
figures/       figures 1-7 (Chinese labels) and a three-panel diagnostic
figures/en/    the manuscript figures in English, regenerated from saved outputs
results/       small summary JSON/CSV outputs from the analysis
```

## Data

FluSight forecast hub: <https://github.com/cdcepi/FluSight-forecast-hub>

- 4,810 submission files from 144 models, target `wk inc flu hosp`, 23 quantiles, horizons 0-3.
- Truth: the hub's hospital-admission file (`target-hospital-admissions.csv`, 53 jurisdictions) and NSSP ED influenza-visit proportion file (`target-ed-visits-prop.csv`, 52 jurisdictions), 2022-02-05/2022-10-01 to 2026-12-05, from hub commit `2eb3924` (see `results/hub_commit.txt`).
- Main panel: 52 US subnational jurisdictions. The US national series (44.9% of ensemble total WIS) is reported separately.
- Partial 2026-27 season (8,943 forecasts) is excluded from the main summaries.

## Environment

Python 3.11 with numpy, pandas, scipy, and matplotlib (all verified outputs regenerated under Python 3.11.x). Six CPU cores, 12 GB RAM, no GPU. The full chain takes about 12 minutes.

## Reproducing

The scripts resolve paths through `code/paths.py`: `FLUSIGHT_STUDY` (default `/workspace/study`) must contain `hub/` (the FluSight hub clone) and `out/` (intermediates), `FLUSIGHT_VINTAGES` (optional, default `<FLUSIGHT_STUDY>/../vintages`) holds historical hospital truth CSV snapshots and `manifest.json` for `vintage_sensitivity.py` and `leading_ed.py`, `FLUSIGHT_VINTAGES_ED` (optional, default `<FLUSIGHT_STUDY>/../vintages_ed`) holds the 28 archived 2025–26 ED snapshots and `manifest.json` for `leading_ed.py`, and figures are written to `FLUSIGHT_FIGS` (default `/workspace/out`). Set these variables to reproduce in another layout. The hub commit used here is recorded in `results/hub_commit.txt`.

```bash
bash code/run_all.sh
```

Chain, in order: `pass1` -> `events` -> `phase` -> `recal` -> `rev_prep` -> `rev_score` -> `rev_summary` -> `rev2_extra` -> `rev2_lambda` -> `gate` -> `sensitivity` -> `us_series` -> `event_sensitivity` -> `causal_aci` -> `table4` -> `causal_aci_tables` -> `vintage_sensitivity` -> `robustness_extra` -> `prose_diagnostics` -> `leading_ed` -> `diag_fig` -> `figs_manuscript`. `causal_aci.py` produces all causal online-scale, per-quantile, unanchored additive quantile (`add_quant`), and `shared-h0` results; `gate.py` runs the strictly causal lag-1 hospitalisation growth gate (`target_end_date <= reference_date - 7d`) and LOSO ablations; `vintage_sensitivity.py` evaluates real-time hub snapshots (2024–26) and additional reporting delay; `robustness_extra.py` runs the `(h, d)` disaggregation, calibrated peak-selection null check, and per-100k / log-WIS robustness checks; `prose_diagnostics.py` saves all in-text diagnostics (`results/prose_diagnostics.json`); `leading_ed.py` computes the Leading-ED Asymmetric Upper-Tail Recalibration method, ablations, per-season CIs, 2024–26 real-time hospital vintage checks, and simultaneous 28-snapshot 2025–26 ED+hospital vintage checks (`results/leading_ed.json`).

## Key results

| Result | Number |
|---|---|
| Pre-peak 95% coverage (n = 1,399) | 0.504 |
| Observations above the upper bound / below the lower bound | 49.6% / 0.0% |
| Log-location shift: coverage, count WIS change (log WIS change) | 0.827, -34.6% (-38.9%) |
| Width term on the log scale, original vs shifted | 0.101 vs 0.101 |
| Post-peak WIS, original vs log-location | 108.9 vs 413.3 |
| Symmetric online scale, best pre-peak coverage | 0.738 (gamma = 0.30) |
| Symmetric online scale, post-peak WIS change at gamma = 0.30 | +13.0% |
| Per-quantile scale adaptation, best pre-peak coverage | 0.777 (gamma = 0.30, post-peak +29.9%) |
| Unanchored additive quantile tracker, best pre-peak coverage | 0.856 (gamma = 0.30, post-peak +174.5%) |
| Causal lag-1 hosp gate (theta = 0.20), pooled WIS | 65.2 -> 77.4 (+12.2, 95% CI [+8.7, +16.0], LOSO fails) |
| **Leading-ED accel + upper-tail, pooled all-phase WIS** | **65.2 -> 62.2 (-2.95, 95% CI [-3.73, -2.26])** |
| Leading-ED accel + upper-tail, per-season delta (23-24 / 24-25 / 25-26) | -1.00 / -6.25 / -1.87 (all 95% CIs < 0) |
| Leading-ED accel + upper-tail, pre-peak cov / WIS; post-peak cov / WIS | 0.675 / 231.5; 0.922 / 111.2 |
| Leading-ED accel + upper-tail, 2024-26 RT hosp / 2025-26 RT both / lag-14 | -3.48 / -1.49 / -1.19 (all CIs < 0) |
| Leading-ED accel + upper-tail, per-100k WIS / log-WIS delta | -0.044 [-0.053, -0.036] / -0.0071 [-0.0082, -0.0061] |

## Caveats

- Main truth data are final revised values (supplemented in `code/vintage_sensitivity.py` by 55 archived 2024–26 real-time snapshots and a 14-day reporting delay check).
- Event labels (peaks and troughs) are located on the complete series and are not known in real time.
- Three seasons only; the 52 jurisdictions are strongly synchronised within a season, so seasons are not replicates.
- The gate threshold is selected on the same sample on which it is evaluated; the held-out test is the honest comparison.

## Status

All pre-submission patches and Tier-B peer-review revisions have been applied, verified, and compiled into `manuscript/paper-6.tex` and `manuscript/paper-6.pdf`:
- Causal online scale (`code/causal_aci.py`) fixes the `shared-h0` queue filter, median-zero guard consistency, `[0.5, 3.0]` clipping, and adds the unanchored additive quantile tracker (`add_quant`).
- Causal growth gate (`code/gate.py`) fixes the 1-week horizon-0 leakage in `g0` (using strictly lag-1 `y_{t-7}` vs `y_{t-14}`), corrects the unconditional shoulder delta (`+23.6`, not `-91.3`), and adds 3-fold LOSO ablations.
- Robustness scripts (`code/vintage_sensitivity.py`, `code/robustness_extra.py`) add real-time hub vintage evaluations (55 snapshots, 2024–26), `(h, d)` disaggregation, a calibrated peak-selection null check, and population-normalised (per-100k) and log-WIS comparisons.
- All 8 English manuscript figures (`figures/en/`, including `fig8-leading-ed.png`) and `figures/diag-three-checks.png` are regenerated from saved outputs with consistent terminology (`Fixed-width shift`, `Online scale (ACI-style)`, gate threshold `theta`) and zero label collisions.
- 43 academic references verified against Crossref, arXiv, PMLR, and journal records (`patches/refs-with-ids.md`), plus 2 official CDC NSSP and FluSight Forecast Hub citations (45 total).
