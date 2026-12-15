"""Figures for the five revision experiments, drawn only from results/revision/*.csv|json (no new numbers).
Palette: reference categorical slots 1-2 (blue #2a78d6, orange #eb6834) + neutral greys; checked with validate_palette.js.
Output: figures/revision/fig_exp{1..5}_*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from revlib import FIG, RES

BLUE, ORANGE, GREY, INK, MUTED = '#2a78d6', '#eb6834', '#8a8985', '#0b0b0b', '#52514e'
if os.environ.get('FIG_NOTITLE') == '1':   # manuscript variant: the caption carries the title
    matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white',
                     'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.grid': True, 'grid.color': '#e6e5e1', 'grid.linewidth': .6})


def forest(ax, labels, series, xlabel, title=None, zero=True):
    """series: list of (name, color, marker, df rows aligned with labels: est, lo, hi)."""
    k = len(series)
    ys = np.arange(len(labels))[::-1]
    for i, (nm, col, mk, d) in enumerate(series):
        off = (i - (k - 1) / 2) * 0.22
        ax.hlines(ys + off, d['lo'], d['hi'], color=col, lw=1.6)
        ax.plot(d['est'], ys + off, mk, color=col, ms=4.5, label=nm, mec='white', mew=.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    if zero:
        ax.axvline(0, color=INK, lw=.8)
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, fontsize=9, loc='left')


# ------------------------------------------------------------------ Fig 1: M2 inference
st = pd.read_csv(RES / 'exp1_arm_stats.csv')
arms = ['uncond_sym', 'uncond_upper', 'hosp_gate_sym_020', 'hosp_accel_upper', 'ed_accel_sym', 'ed_pos_upper', 'ed_loso_upper', 'ed_accel_upper']
lab = ['Uncond. symmetric', 'Uncond. upper', 'Hosp gate 0.20', 'Hosp-accel + upper', 'ED-accel + sym.', 'ED-pos + upper', 'ED-LOSO + upper', 'ED-accel + upper (focal)']
scopes = ['all', '2023-24', '2024-25', '2025-26']
fig, axs = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
panel_lets = ['A', 'B', 'C', 'D']
for plet, ax, sc in zip(panel_lets, axs, scopes):
    ser = []
    for sch, nm, col, mk in [('legacy', 'season × jurisdiction', GREY, 's'), ('week', 'season × week clusters', BLUE, 'o'), ('mbb8', 'moving block, 8 weeks', ORANGE, 'D')]:
        d = st[(st.scope == sc) & (st.metric == 'd_wis') & (st.scheme == sch)].set_index('arm').loc[arms].reset_index()
        ser.append((nm, col, mk, d))
    # clip the huge unconditional-symmetric intervals for legibility
    ptitle = f'{plet}. Pooled, 3 seasons' if sc == 'all' else f'{plet}. {sc.replace("-", "–")}'
    forest(ax, lab, ser, 'change in mean WIS (count scale)', ptitle)
    ax.set_xlim(-14, 16)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=8, frameon=False)
fig.suptitle('Exp. 1: dependence-robust 95% intervals for the ablation arms (x-axis clipped at -14/+16; unconditional symmetric reaches +86)', fontsize=9.5, x=.01, ha='left')
fig.tight_layout(rect=(0, .06, 1, .97))
fig.savefig(FIG / 'fig_exp1_ablation_intervals.png', dpi=170, bbox_inches='tight', pad_inches=0.08)
plt.close(fig)

# ------------------------------------------------------------------ Fig 2: M3/M6
ca = pd.read_csv(RES / 'exp2_contrasts.csv')
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
steps = ['chainA 1 upper-tail operator, any sign of b56', 'chainA 2 + require b56 > 0', 'chainA 3 + hospital growth > 0 and non-decelerating',
         'chainA 4 hospital trigger replaced by ED trigger (ED increment)', 'total: focal minus original']
slab = ['1 upper-tail operator', r'2 + $b_{56} > 0$', '3 + hospital acceleration', r'4 hospital $\to$ ED trigger', 'Total (focal)']
ser = []
for sch, nm, col, mk in [('legacy', 'season × jurisdiction', GREY, 's'), ('week', 'season × week clusters', BLUE, 'o'), ('mbb4', 'moving block, 4 weeks', ORANGE, 'D')]:
    d = pd.DataFrame([ca[(ca.contrast == s) & (ca.scope == 'all') & (ca.metric == 'd_wis') & (ca.scheme == sch)].iloc[0] for s in steps])
    ser.append((nm, col, mk, d))
forest(axs[0], slab, ser, 'change in mean WIS', 'A. Decomposition of the focal gain')
axs[0].legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(1.1, -.18), ncol=3)
cn = 'ED-accel minus Hosp-accel (upper-tail)'
sc_l = ['all', '2023-24', '2024-25', '2025-26']
ser = []
for sch, nm, col, mk in [('legacy', 'season × jurisdiction', GREY, 's'), ('week', 'season × week clusters', BLUE, 'o'), ('mbb4', 'moving block, 4 weeks', ORANGE, 'D')]:
    d = pd.DataFrame([ca[(ca.contrast == cn) & (ca.scope == s) & (ca.metric == 'd_wis') & (ca.scheme == sch)].iloc[0] for s in sc_l])
    ser.append((nm, col, mk, d))
forest(axs[1], ['Pooled', '2023–24', '2024–25', '2025–26'], ser, 'ED minus hospital trigger, change in mean WIS', 'B. ED vs hospital trigger (upper-tail operator)')
ll = pd.read_csv(RES / 'exp2_lead_lag.csv')
ll = ll[(ll.window.str.startswith('full')) & ll.lag_weeks_ED_leads.isin([str(i) for i in range(-3, 4)])]
ll['L'] = ll.lag_weeks_ED_leads.astype(int)
for tr, col, nm in [('levels_raw', GREY, 'levels'), ('diff_log_growth', BLUE, 'weekly log growth'), ('detrended_log_ma9', ORANGE, 'detrended log (9-wk MA)')]:
    d = ll[ll['transform'] == tr].sort_values('L')
    axs[2].plot(d.L, d.mean_corr, '-o', color=col, ms=4, label=nm)
    axs[2].fill_between(d.L, d.lo, d.hi, color=col, alpha=.15, lw=0)
axs[2].axvline(0, color=INK, lw=.8)
axs[2].set_xlabel('lag L (weeks; L > 0: ED leads hospital)')
axs[2].set_ylabel('mean jurisdiction correlation')
axs[2].set_title('C. Lead–lag, 51 jurisdictions (95% block CI)', fontsize=9, loc='left')
axs[2].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(FIG / 'fig_exp2_attribution_leadlag.png', dpi=170, bbox_inches='tight', pad_inches=0.08)
plt.close(fig)

# ------------------------------------------------------------------ Fig 3: M1
G = pd.read_csv(RES / 'exp3_grid_results.csv')
nz = json.load(open(RES / 'exp3_summary.json'))
ood = pd.read_csv(RES / 'exp3_out_of_development.csv')
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
ax = axs[0]
ax.hist(G.d_all.clip(upper=8), bins=40, color=GREY, alpha=.8)
ax.axvline(G.d_all[G.is_focal].iloc[0], color=BLUE, lw=2, label='focal rule, in-sample')
ax.axvline(nz['nested']['wis']['pooled_nested_d_all'], color=ORANGE, lw=2, label='nested LOSO selection')
ax.axvline(0, color=INK, lw=.8)
ax.set_xlabel('pooled change in mean WIS (384 specifications; >8 clipped)')
ax.set_ylabel('number of specifications')
ax.set_title('A. Specification grid', fontsize=9, loc='left')
ax.legend(fontsize=7.5, frameon=False)
ax = axs[1]
folds = nz['nested']['wis']['folds']
xs = np.arange(3)
for i, (key, col, nm) in enumerate([('heldout_d_focal', BLUE, 'focal (fixed)'), ('heldout_d_selected', ORANGE, 'selected on other two seasons'), ('heldout_d_oracle_best_in_hindsight', GREY, 'best in hindsight')]):
    ax.bar(xs + (i - 1) * .27, [folds[f][key] for f in folds], .25, color=col, label=nm)
ax.set_xticks(xs)
ax.set_xticklabels([f.replace('-', '–') for f in folds])
ax.axhline(0, color=INK, lw=.8)
ax.set_ylabel('held-out change in mean WIS')
ax.set_title('B. Nested leave-one-season-out', fontsize=9, loc='left')
ax.legend(fontsize=7.5, frameon=False, loc='lower left')
ax = axs[2]
o = ood[(ood.model == 'FluSight-ensemble') & (ood.arm == 'focal ED-accel+upper')].iloc[0]
pw = json.loads(o.per_week_delta)
ax.bar(range(len(pw)), list(pw.values()), color=BLUE)
ax.set_xticks(range(len(pw)))
ax.set_xticklabels([k[5:] for k in pw], rotation=45)
ax.axhline(0, color=INK, lw=.8)
ax.set_ylabel('change in mean WIS (subnational)')
ax.set_title('C. 2026–27 weeks in the hub (ensemble, focal rule)', fontsize=9, loc='left')
fig.tight_layout()
fig.savefig(FIG / 'fig_exp3_specification_risk.png', dpi=170, bbox_inches='tight', pad_inches=0.08)
plt.close(fig)

# ------------------------------------------------------------------ Fig 4: M4
cv = pd.read_csv(RES / 'exp4_coverage_by_phase.csv')
fc = ['FluSight-ensemble', 'FluSight-baseline', 'RW-log (causal)', 'RW-log (width-matched to ensemble)', 'Damped-trend (causal)', 'Damped-trend (width-matched to ensemble)']
fl = ['Ensemble', 'Hub baseline', 'RW-log, calibrated width', 'RW-log, ensemble width', 'Damped trend, calibrated width', 'Damped trend, ensemble width']
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axs[0]
ys = np.arange(len(fc))[::-1]
for nm, col, mk, scope in [('stable phase', GREY, 'o', 'phase:stable'), ('pre-peak (retrospective label)', BLUE, 'D', 'phase:turn_peak')]:
    d = cv[cv.scope == scope].set_index('forecaster').loc[fc]
    ax.hlines(ys, d.cov95_lo, d.cov95_hi, color=col, lw=1.6)
    ax.plot(d.cov95, ys, mk, color=col, ms=5, label=nm)
ax.axvline(.95, color=INK, lw=.8, ls='--')
ax.set_yticks(ys)
ax.set_yticklabels(fl)
ax.set_xlabel('empirical 95% coverage (week-cluster 95% CI)')
ax.set_title('A. Selection by the label alone, causal forecasters', fontsize=9, loc='left')
ax.legend(fontsize=7.5, frameon=False, loc='lower left')
ax = axs[1]
s4 = pd.read_csv(RES / 'exp4_origin_observable_strata.csv')
s4 = s4[(s4.variable == 'ED_growth_ged0') & s4.forecaster.isin(['FluSight-ensemble'])]
bins = ['<=-0.15', '(-0.15,-0.05]', '(-0.05,0.05]', '(0.05,0.15]', '>0.15']
blabs = ['≤ −0.15', '(−0.15, −0.05]', '(−0.05, 0.05]', '(0.05, 0.15]', '> 0.15']
d = s4.set_index('bin').loc[bins]
x = np.arange(len(bins))
ax.vlines(x, d.cov95_all_lo, d.cov95_all_hi, color=BLUE, lw=1.6)
ax.plot(x, d.cov95_all_rows, 'o', color=BLUE, ms=5, label='all rows in stratum')
ax.plot(x, d.cov95_prepeak, 'D', color=ORANGE, ms=5, label='pre-peak rows only (label)')
ax.axhline(.95, color=INK, lw=.8, ls='--')
ax.set_xticks(x)
ax.set_xticklabels(blabs, rotation=20)
ax.set_xlabel(r'ED log growth at the forecast origin, $g_{\mathrm{ED},0}$')
ax.set_ylabel('ensemble 95% coverage')
ax.set_title('B. Origin-observable strata (no outcome-based label)', fontsize=9, loc='left')
ax.legend(fontsize=7.5, frameon=False, loc='center left', bbox_to_anchor=(0, .35))
fig.tight_layout()
fig.savefig(FIG / 'fig_exp4_selection_null.png', dpi=170, bbox_inches='tight', pad_inches=0.08)
plt.close(fig)

# ------------------------------------------------------------------ Fig 5: M5
s5 = pd.read_csv(RES / 'exp5_arm_stats.csv')
sel = ['focal_ED-accel_upper', 'hosp-accel_upper', 'aci_sym_series_nested', 'aci_asym_series_nested', 'aci_sym_pooled_nested', 'aci_asym_pooled_nested',
       'ols_b56_upper', 'ols_b56+hosp_upper', 'ols_b56+ED_upper', 'qr_b56', 'qr_b56+hosp', 'qr_b56+ED']
sl = ['Focal ED-accel + upper', 'Hosp-accel + upper', r'ACI symmetric (series), nested $\gamma$', r'ACI asymmetric (series), nested $\gamma$', r'ACI symmetric (pooled), nested $\gamma$',
      r'ACI asymmetric (pooled), nested $\gamma$', r'OLS $b_{56}$ + upper', r'OLS $b_{56}$ + hosp growth + upper', r'OLS $b_{56}$ + ED growth + upper', r'QR $b_{56}$', r'QR $b_{56}$ + hosp growth', r'QR $b_{56}$ + ED growth']
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
for plet, ax, sc in zip(['A', 'B'], axs, ['all', 'phase:post_peak']):
    ser = []
    for sch, nm, col, mk in [('legacy', 'season × jurisdiction', GREY, 's'), ('week', 'season × week clusters', BLUE, 'o'), ('mbb4', 'moving block, 4 weeks', ORANGE, 'D')]:
        d = s5[(s5.scope == sc) & (s5.metric == 'd_wis') & (s5.scheme == sch)].set_index('arm').loc[sel].reset_index()
        ser.append((nm, col, mk, d))
    forest(ax, sl, ser, 'change in mean WIS', f'{plet}. Pooled, all phases' if sc == 'all' else f'{plet}. Post-peak rows')
    ax.set_xlim(-15, 15 if sc == 'all' else 80)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1))
fig.savefig(FIG / 'fig_exp5_baselines.png', dpi=170, bbox_inches='tight', pad_inches=0.08)
plt.close(fig)
print('figures written to', FIG)
