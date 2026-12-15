# Interval Failure Around Influenza Hospital-Admission Turning Points & Phase-Aware Seasonal Residual Allocation (PSRA)

This repository houses the code, pinned-hub experimental outputs, and reproducible manuscripts for studying directional prediction-interval failure around influenza hospital-admission peaks in CDC FluSight hub forecasts.

## Current Primary Manuscript (v2 — PSRA Applied-Methods Release)

- **Title:** *Phase-aware seasonal residual allocation of influenza hospital-admission prediction intervals around epidemic peaks*
- **Compiled PDF:** [`manuscript/v2/paper.pdf`](manuscript/v2/paper.pdf) (16 pages; XeLaTeX/BibTeX build, 139/139 verified numerical tokens, zero warnings)
- **Method (`code/v2/psra_core.py`):** Fixes the forecast median and exact relative 95% log-width $W = \log(1+u)-\log(1+l)$ (reflecting lower bounds clipped at zero into the upper tail), estimating the lower-tail allocation fraction $\lambda_{w,h}\in[0.3,0.7]$ on circular ISO calendar-week windows ($w\pm 3$) from non-target seasons via fixed-width empirical log-WIS minimization and switching to $\lambda_{\mathrm{down}}=0.7$ when lagged ED visit growth turns negative.
- **Key Verified Results (2023–26 Subnational FluSight Ensemble, $n=17,674$):**
  - **Pooled dual-scale gains (LOSO, 5,000 season $\times$ week clusters):** log-WIS $\Delta = -0.0208$ ($-6.4\%$ relative; 95\% CI $[-0.0308, -0.0112]$), count-WIS $\Delta = -4.39$ ($-6.7\%$ relative; 95\% CI $[-7.52, -1.08]$).
  - **Peak-adjacent recovery & restrained post-peak cost:** peak-adjacent 95\% coverage rises from $0.504$ to $0.751$ ($\Delta\text{log-WIS} = -0.082$), while post-peak reversal cost is limited to $+0.014$ log-WIS.
  - **Seasonal & causal robustness:** all three seasons yield negative point estimates on both scales; strictly chronological calibration (past seasons only, 2024–26) gives $-0.0231$ log-WIS and $-5.95$ count-WIS; real-time replay over 28 historical ED snapshots in 2025–26 maintains $96.09\%$ switch agreement ($-0.0207$ vs.\ $-0.0206$ revised log-WIS).
  - **Same-panel benchmarks ($n=17,674$):** only PSRA and plug-in PSRA-QR ($-0.0200$ log / $-4.28$ count) achieve simultaneous dual-scale statistical significance with balanced post-peak cost; Rumack seasonal PIT fails count-WIS significance ($-2.48$ $[-9.48, +4.90]$, post-peak $+0.071$ log) and quantile regression pays $+0.065$ post-peak log-WIS ($-4.10$ $[-13.77, +7.29]$ count).
  - **2026–27 generalization & origin-causal shift safeguards ($n=1,560$):** in the unusually intense, already overcovered ($0.987$) early 9 weeks of 2026–27, raw PSRA is neutral on log-WIS ($-0.0025$ $[-0.0071, +0.0031]$) with $+2.34$ count-WIS cost; origin-causal intensity ($>1.5\times$ calibration max) and trailing-coverage ($\ge 0.97$) safeguards reduce 2026–27 count cost to $+0.06$ and $+0.22$ while retaining $>92.8\%$ of 2023–26 gains.
- **Rebuilding v2:**
  ```bash
  python code/v2/exp_v2_main_and_baselines.py
  python code/v2/exp_v2_ablation_causality.py
  python code/v2/exp_v2_later_vintage.py
  python code/v2/make_v2_numbers_and_tables.py
  python code/v2/make_v2_figures.py
  python code/v2/verify_v2_numbers.py
  ```
  (Note: `code/v2/exp_v2_members71.py` provides the stratified multi-season / single-season reproduction pipeline for the full 71-model hub archive when fetched locally; quantitative claims in `manuscript/v2/` are scoped strictly to the verified ensemble panels.)

## Archived v1 Release (`v1-final` tag & `manuscript/revised/`)

The finalized diagnostic and ED-acceleration upper-tail recalibration manuscript (v1) is preserved untouched at git tag `v1-final` and in [`manuscript/revised/paper.pdf`](manuscript/revised/paper.pdf), with all legacy/revision scripts under [`code/`](code/) and results under [`results/`](results/).

## Environment & Requirements

Tested with Python 3.11 (`numpy`, `pandas`, `scipy`, `matplotlib`, `pyarrow`, `PyYAML`, `scikit-learn`) and XeLaTeX / BibTeX (see [`requirements.txt`](requirements.txt)). Data sourced from the public [CDC FluSight Forecast Hub](https://github.com/cdcepi/FluSight-forecast-hub) pinned at commit `2eb3924`.
