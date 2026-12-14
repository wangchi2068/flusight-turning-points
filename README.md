# Turning-point coverage deficits in influenza hospital-admission forecasts

Analysis code, figures and materials for the manuscript *Turning-point coverage deficits in influenza hospital-admission forecasts: location, width and lag*.

The study asks where the coverage of the FluSight ensemble goes when an epidemic turns. Using 668,633 scored forecasts from 52 non-US jurisdictions over three complete seasons (180 events; 183 across all 53 jurisdictions, the extra 3 peaks belonging to the US national series), it separates a one-sided location error from a width error, shows why a location correction does not survive the peak, and tests whether a single growth-based gate can be switched on only while the series accelerates.

## What is here

```
code/          analysis scripts (research code, not a packaged library)
report/        frozen Chinese analysis report with all tables and numbers
manuscript/    manuscript draft (PDF)
patches/       pre-submission corrections and the verified reference identifier list
figures/       figures 1-7 (Chinese labels) and a three-panel diagnostic
figures/en/    the manuscript figures in English, regenerated from saved outputs
results/       small summary JSON/CSV outputs from the analysis
```

## Data

FluSight forecast hub: <https://github.com/cdcepi/FluSight-forecast-hub>

- 4,810 submission files from 144 models, target `wk inc flu hosp`, 23 quantiles, horizons 0-3.
- Truth: the hub's hospital-admission file for 53 jurisdictions, 2022-02-05 to 2026-12-05, final revised values, from hub commit `2eb3924` (see `results/hub_commit.txt`).
- Main panel: 52 non-US jurisdictions. The US national series (44.8% of total WIS) is reported separately.
- Partial 2026-27 season (8,943 forecasts) is excluded from the main summaries.

## Environment

Python 3.14 with pandas 3.1.1, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2. Six CPU cores, 12 GB RAM, no GPU. The full chain takes about 12 minutes.

## Reproducing

The scripts resolve paths through `code/paths.py`: `FLUSIGHT_STUDY` (default `/workspace/study`) must contain `hub/` (the FluSight hub clone) and `out/` (intermediates), and figures are written to `FLUSIGHT_FIGS` (default `/workspace/out`). Set the two variables to reproduce in another layout. The hub commit used here is recorded in `results/hub_commit.txt`.

```bash
bash code/run_all.sh
```

Chain, in order: `pass1` -> `events` -> `phase` -> `recal` -> `rev_prep` -> `rev_score` -> `rev_summary` -> `aci2` -> `rev2_extra` -> `rev2_lambda` -> `rev3_boot` -> `table4` -> `gate` -> `sensitivity` -> `us_series` -> `event_sensitivity` -> `causal_aci` -> `causal_aci_tables` -> `diag_fig` -> `figs` -> `rev_figs` -> `rev3_figs`. `causal_aci.py` is the script behind every online-scale number in the manuscript; `aci2.py` is kept for the legacy non-causal variant. `table4.py` recomputes Table 4 under one seed and is the single source for Table 4 and Figure 2B; `gate.py`, `sensitivity.py`, `us_series.py` and `event_sensitivity.py` produce the growth-gate table (including leave-one-season-out), Tables 6A-6C, the US national series, and the alternative event definition (25% amplitude, 6-week separation) with the 2026-27 partial season; `events.py` writes `events.csv`; their output is in `results/`.

## Key results

| Result | Number |
|---|---|
| Pre-peak 95% coverage (n = 1,399) | 0.504 |
| Observations above the upper bound / below the lower bound | 49.6% / 0.0% |
| Log-location shift: coverage, WIS change | 0.827, -34.7% |
| Width term on the log scale, original vs shifted | 0.101 vs 0.101 |
| Post-peak WIS, original vs log-location | 108.9 vs 413.3 |
| Symmetric online scale, best pre-peak coverage | 0.738 (gamma = 0.30) |
| Symmetric online scale, post-peak WIS change at gamma = 0.30 | +13.0% |
| Per-quantile online scale, best pre-peak coverage | 0.777 (gamma = 0.30) |
| Per-quantile online scale, post-peak WIS change | +30.0% |
| Growth gate, pooled WIS | 65.2 -> 60.5 (-7.2%) |
| Growth gate held out on 2025-26 | +8.2 |

## Caveats

- Truth data are final revised values, not the values visible at the forecast origin; this gives a mild look-ahead.
- Event labels (peaks and troughs) are located on the complete series and are not known in real time.
- Three seasons only; the 52 jurisdictions are strongly synchronised within a season, so seasons are not replicates.
- The gate threshold is selected on the same sample on which it is evaluated; the held-out test is the honest comparison.

## Status

The manuscript is a draft. `patches/P0-1-aci-correction.md` records a confirmed defect in the online-scale arm: the original update used outcomes before they were available and reset the scale at phase boundaries. A first correction pass fixed the update order but left the clipping at its old default, so the published numbers mixed two clipping ranges; version 2 fixes the default to [0.5, 3.0], recomputes every table, and supersedes the earlier numbers. Corrected tables and replacement text are in that file; `code/causal_aci.py` and `code/causal_aci_tables.py` reproduce them. `patches/final-patches.md` now carries two batches: the original four corrections (three sentences that still say asymmetric methods were not run, the missing -0.072 correlation in Table 6C, the clipping note, reference identifiers) and a second batch covering the event count (180 non-US, not 183), the count-versus-log scale mix in section 4.4, the unified Table 4, the Figure 7 outliers, and the three reference upgrades. `figs.py`, `rev_figs.py` and `rev3_figs.py` carry Chinese labels and reproduce the exploratory versions; `figs_manuscript.py` regenerates all seven manuscript figures in English from the same saved outputs, with the causal online-scale arm in Figures 2 and 4. All 43 references were checked against Crossref or arXiv on 2026-12-14; `patches/refs-with-ids.md` gives the identifiers.
