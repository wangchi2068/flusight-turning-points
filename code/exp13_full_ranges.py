"""Redraw manuscript figures 08, 10 and 11 directly from the saved revision CSVs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'code/results/revision'
OUT = ROOT / 'paper/figures'
BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#777773'
SEASONS = ['2023-24', '2024-25', '2025-26']

ARMS = {
    'uncond_sym': 'Uncond. symmetric', 'uncond_upper': 'Uncond. upper',
    'hosp_gate_sym_020': 'Hosp gate 0.20', 'hosp_accel_upper': 'Hosp-accel + upper',
    'ed_accel_sym': 'ED-accel + sym.', 'ed_pos_upper': 'ED-pos + upper',
    'ed_loso_upper': 'ED-LOSO + upper', 'ed_accel_upper': 'ED-accel + upper (focal)',
}
BASELINES = {
    'focal_ED-accel_upper': 'Focal ED-accel + upper', 'hosp-accel_upper': 'Hosp-accel + upper',
    'aci_sym_series_nested': 'ACI symmetric (series)', 'aci_asym_series_nested': 'ACI asymmetric (series)',
    'aci_sym_pooled_nested': 'ACI symmetric (pooled)', 'aci_asym_pooled_nested': 'ACI asymmetric (pooled)',
    'ols_b56_upper': 'OLS b56 + upper', 'ols_b56+hosp_upper': 'OLS b56 + hosp growth + upper',
    'ols_b56+ED_upper': 'OLS b56 + ED growth + upper', 'qr_b56': 'QR b56',
    'qr_b56+hosp': 'QR b56 + hosp growth', 'qr_b56+ED': 'QR b56 + ED growth',
}


def save(fig, name):
    fig.savefig(OUT / name, dpi=260, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def intervals(experiment, arms, scopes, titles, weeks, name):
    data = pd.read_csv(RES / f'exp{experiment}_arm_stats.csv')
    data = data[data.metric == 'd_wis'].set_index(['scope', 'scheme', 'arm'])
    assert data.index.is_unique
    rows = len(scopes) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, 6.9 if rows == 2 else 5.5), sharey=True)
    y = np.arange(len(arms))[::-1]
    schemes = [('legacy', 'Season × jurisdiction', GREY, 's'), ('week', 'Season × week', BLUE, 'o'),
               (f'mbb{weeks}', f'Moving blocks of {weeks} weeks', ORANGE, 'D')]
    for ax, scope, title in zip(axes.flat, scopes, titles, strict=True):
        ax.set_title(title, loc='left')
        ax.axvline(0, color='black', lw=.85)
        ax.set_yticks(y, labels=list(arms.values()))
        ax.set_ylim(-.58, len(arms) - .42)
        for offset, (scheme, label, color, marker) in zip([-.26, 0, .26], schemes):
            d = data.xs((scope, scheme), level=('scope', 'scheme')).loc[list(arms)]
            assert np.isfinite(d[['lo', 'est', 'hi']]).all().all() and (d.lo <= d.hi).all()
            ax.hlines(y + offset, d.lo, d.hi, color=color, lw=1.5)
            ax.plot(d.est, y + offset, marker, color=color, ms=4.1, mec='white', mew=.5, label=label)
        if rows == 2:
            ax.set_xscale('asinh', linear_width=3)
            ax.set_xticks([-30, -10, -3, 0, 3, 10, 30, 70, 150],
                          labels=['−30', '−10', '−3', '0', '3', '10', '30', '70', '150'])
            ax.set_xlim(-35, 180)
            ax.minorticks_off()
        else:
            ax.margins(x=.055)
        lo, hi = ax.get_xlim()
        assert lo < ax.dataLim.xmin and hi > ax.dataLim.xmax
        print(name, scope, ax.dataLim.intervalx, 'within', (lo, hi))
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.supxlabel('Change in mean WIS' + (' (asinh scale)' if rows == 2 else ''), y=.063 if rows == 2 else .08, fontsize=10)
    fig.tight_layout(rect=(0, .09 if rows == 2 else .12, 1, 1))
    save(fig, name)


def specification_grid():
    grid = pd.read_csv(RES / 'exp3_grid_results.csv')
    nested = pd.read_csv(RES / 'exp3_nested_loso.csv')
    nested = nested[(nested.objective == 'wis') & (nested.scheme == 'week')].pivot(index='scope', columns='arm', values='est')
    weekly = pd.read_csv(RES / 'exp3_out_of_development.csv')
    changes = json.loads(weekly.loc[(weekly.model == 'FluSight-ensemble') & (weekly.arm == 'focal ED-accel+upper'), 'per_week_delta'].item())
    fig, ((full, detail), (folds, weeks)) = plt.subplots(2, 2, figsize=(10, 6.6), layout='constrained')
    for ax, bins, title in [(full, np.arange(-4, 43), 'A1. All 384 specifications'),
                            (detail, np.linspace(-4, 2, 31), 'A2. Detail from −4 to +2')]:
        counts, _, _ = ax.hist(grid.d_all, bins=bins, color=GREY, alpha=.8, edgecolor='white', linewidth=.3)
        if ax is full:
            assert counts.sum() == len(grid) == 384
            ax.set_yscale('function', functions=(np.sqrt, np.square))
            ax.set_yticks([0, 1, 5, 15, 30, 60, 100, 150])
            ax.set_ylim(0, max(155, counts.max() * 1.1))
        ax.axvline(grid.loc[grid.is_focal, 'd_all'].item(), color=BLUE, lw=1.8, label='Focal rule')
        ax.axvline(nested.at['all', 'nested_selected'], color=ORANGE, lw=1.8, label='Nested selection')
        ax.axvline(0, color='black', lw=.8)
        ax.set_title(title, loc='left')
        ax.set_xlabel('Pooled change in mean WIS')
        ax.set_ylabel('Specifications' + (' (square-root scale)' if ax is full else ''))
        ax.legend(frameon=False, loc='upper right')
    for i, (values, color, label) in enumerate([
            (nested.loc[SEASONS, 'focal_fixed'], BLUE, 'Focal rule'),
            (nested.loc[SEASONS, 'nested_selected'], ORANGE, 'Selected on other two seasons'),
            ([grid[f'd_{s}'].min() for s in SEASONS], GREY, 'Best in hindsight')]):
        folds.bar(np.arange(3) + (i - 1) * .27, values, .25, color=color, label=label)
    folds.set_xticks(range(3), SEASONS)
    folds.set_title('B. Nested leave-one-season-out', loc='left')
    folds.set_ylabel('Held-out change in mean WIS')
    folds.legend(frameon=False, loc='lower left', fontsize=8)
    weeks.bar(range(len(changes)), list(changes.values()), color=BLUE)
    weeks.set_xticks(range(len(changes)), [date[5:] for date in changes], rotation=40)
    weeks.set_title('C. Focal rule, 2026–27 ensemble', loc='left')
    weeks.set_ylabel('Change in mean WIS')
    for ax in (weeks, folds):
        ax.axhline(0, color='black', lw=.8)
    save(fig, 'fig_10_specrisk.png')


if __name__ == '__main__':
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'axes.axisbelow': True,
                         'grid.color': '#e6e5e1', 'grid.linewidth': .6, 'legend.fontsize': 9})
    intervals(1, ARMS, ['all', *SEASONS], ['A. Pooled, 3 seasons', 'B. 2023–24', 'C. 2024–25', 'D. 2025–26'], 8, 'fig_08_arms.png')
    specification_grid()
    intervals(5, BASELINES, ['all', 'phase:post_peak'], ['A. Pooled, all phases', 'B. Post-peak rows'], 4, 'fig_11_baselines.png')
