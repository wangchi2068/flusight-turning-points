"""Generate 5 publication-grade 300-DPI figures for manuscript/v2/."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY_MINI = Path(r'D:\codeg_work\论文相关\1215\output\flusight-review\work_new\mini')
if 'FLUSIGHT_STUDY' not in os.environ and STUDY_MINI.exists():
    os.environ['FLUSIGHT_STUDY'] = str(STUDY_MINI)

sys.path.insert(0, str(ROOT / 'code'))
import revlib as r  # noqa: E402

RES = ROOT / 'results' / 'v2'
FIG = ROOT / 'manuscript' / 'v2' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'axes.unicode_minus': True,
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
})


def fig1_diagnostic() -> None:
    em = r.ensemble_panel()
    hosp = r.hosp_series()
    hsub = hosp[(hosp['location'] != 'US') & (hosp['date'] >= '2023-10-01') & (hosp['date'] <= '2026-06-01')].copy()
    wsum = hsub.groupby('date')['value'].sum().reset_index().sort_values('date')

    main_res = json.loads((RES / 'main_results.json').read_text(encoding='utf-8'))
    diag = main_res['diagnostic']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={'width_ratios': [1.18, 1.05]})

    ax1.plot(wsum['date'], wsum['value'] / 1000.0, color='#1f4e79', lw=1.6)
    # Mark exact summed seasonal maximum dates cleanly
    for s_start, s_end in [('2023-10-01', '2024-06-01'), ('2024-10-01', '2025-06-01'), ('2025-10-01', '2026-06-01')]:
        win = wsum[(wsum['date'] >= s_start) & (wsum['date'] <= s_end)]
        pk = win.loc[win['value'].idxmax()]
        ax1.axvline(pk['date'], color='#b22222', ls='--', lw=0.9, alpha=0.75)
        ax1.plot(pk['date'], pk['value'] / 1000.0, 'o', color='#b22222', ms=4.8)
    ax1.set_ylabel('Weekly admissions (thousands)')
    ax1.set_title('A. Subnational seasonal surges (2023–26)', loc='left', fontweight='bold')
    ax1.grid(axis='y', ls=':', alpha=0.5)
    ax1.tick_params(axis='x', rotation=25)

    strata = [
        ('Peak-adj.\n(n=1,399)', diag['pre']),
        ('Preceding\n(n=628)', diag['pre_d_m1']),
        ('Post-peak\n(n=1,578)', diag['post']),
        ('Stable\n(n=13,188)', diag['stable']),
        ('ED > 0.15\n(n=4,944)', diag['ed_gt_015']),
        ('ED near 0\n(n=2,132)', diag['ed_near_0']),
    ]
    labels = [s[0] for s in strata]
    above_pct = [100.0 * s[1]['above'] / s[1]['n'] for s in strata]
    below_pct = [-100.0 * s[1]['below'] / s[1]['n'] for s in strata]
    x = np.arange(len(labels))
    ax2.bar(x, above_pct, color='#c0392b', width=0.56, label='Above upper 97.5%')
    ax2.bar(x, below_pct, color='#2980b9', width=0.56, label='Below lower 2.5% (downward)')
    ax2.axhline(0, color='#222222', lw=0.8)
    ax2.axhline(2.5, color='#666666', ls=':', lw=0.8)
    ax2.axhline(-2.5, color='#666666', ls=':', lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylabel('95% tail miss rate (%)')
    ax2.set_title('B. Directional miss reversal across phases', loc='left', fontweight='bold')
    ax2.legend(frameon=False, loc='upper right')
    ax2.grid(axis='y', ls=':', alpha=0.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG / 'fig1_diagnostic.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def fig2_mechanism() -> None:
    lt = pd.read_csv(RES / 'lambda_table.csv')
    season_weeks = list(range(40, 53)) + list(range(1, 23))
    w_pos = {w: i for i, w in enumerate(season_weeks)}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.8), gridspec_kw={'width_ratios': [1.2, 1.0, 1.08]})

    colors_h = {0: '#1b9e77', 1: '#d95f02', 2: '#7570b3', 3: '#e7298a'}
    for h in (0, 1, 2, 3):
        sub = lt[(lt['horizon'] == h) & (lt['week'].isin(season_weeks))].groupby('week')['lam_exact'].mean()
        xs = [w_pos[w] for w in season_weeks if w in sub.index]
        ys = [sub.loc[w] for w in season_weeks if w in sub.index]
        ax1.plot(xs, ys, lw=1.5, color=colors_h[h], label=f'h={h}')
    ax1.axhline(0.5, color='#444444', ls='--', lw=0.8)
    tick_w = [40, 46, 52, 6, 12, 18]
    ax1.set_xticks([w_pos[w] for w in tick_w])
    ax1.set_xticklabels([f'W{w}' for w in tick_w])
    ax1.set_ylim(0.28, 0.72)
    ax1.set_yticks([0.30, 0.40, 0.50, 0.60, 0.70])
    ax1.set_xlabel('ISO calendar week (circular season)')
    ax1.set_ylabel(r'Mean LOSO $\hat{\lambda}_{w,h}$')
    ax1.set_title('A. Seasonal prior by horizon', loc='left', fontweight='bold')
    ax1.legend(frameon=False, ncol=2, loc='lower right')
    ax1.grid(axis='y', ls=':', alpha=0.5)

    df_ph = pd.read_csv(RES / 'phase_decomp.csv')
    order_ph = ['turn_peak', 'shoulder', 'post_peak', 'stable', 'turn_trough']
    lbl_ph = ['Peak-\nadj.', 'Shoulder', 'Post-\npeak', 'Stable', 'Trough']
    sub_ph = df_ph.set_index('phase').loc[order_ph]
    xp = np.arange(len(order_ph))
    ax2.bar(xp, sub_ph['lam_mean'], color=['#d95f02', '#e6ab02', '#7570b3', '#1f4e79', '#66a61e'], width=0.56)
    ax2.axhline(0.5, color='#222222', ls='--', lw=0.8)
    for i, val in enumerate(sub_ph['lam_mean']):
        ax2.text(i, val + 0.015, f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(lbl_ph, fontsize=8)
    ax2.set_ylim(0.0, 0.72)
    ax2.set_yticks([0.00, 0.20, 0.40, 0.50, 0.60, 0.70])
    ax2.set_ylabel(r'Mean realized $\lambda$')
    ax2.set_title('B. Mean allocation by phase', loc='left', fontweight='bold')
    ax2.grid(axis='y', ls=':', alpha=0.5)

    w_bar = 0.26
    ax3.bar(xp - w_bar, sub_ph['row_share_pct'], width=w_bar, color='#999999', label='Row share (%)')
    ax3.bar(xp, sub_ph['log_gain_share_pct'], width=w_bar, color='#1f4e79', label='Log-WIS gain (%)')
    ax3.bar(xp + w_bar, sub_ph['cnt_gain_share_pct'], width=w_bar, color='#2a9d8f', label='Count-WIS gain (%)')
    ax3.axhline(0, color='#222222', lw=0.8)
    ax3.set_xticks(xp)
    ax3.set_xticklabels(lbl_ph, fontsize=8)
    ax3.set_ylabel('Share of total (%)')
    ax3.set_title('C. Phase share vs. gain share', loc='left', fontweight='bold')
    ax3.legend(frameon=False, loc='upper left', fontsize=7.6)
    ax3.grid(axis='y', ls=':', alpha=0.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG / 'fig2_mechanism.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def fig3_baselines() -> None:
    df_b = pd.read_csv(RES / 'baselines_table.csv')
    keep = [
        'PSRA (exact WIS)',
        'PSRA-QR (quantile ratio)',
        'v1 ED-accel upper-tail',
        'OLS b56+ED (upper)',
        'QR b56+ED',
        'Rumack seasonal PIT (w+/-3)',
        'Rumack global PIT',
        'ACI asymmetric (pooled, nested)',
        'ACI symmetric (pooled, nested)',
    ]
    short = {
        'PSRA (exact WIS)': 'PSRA (exact WIS)',
        'PSRA-QR (quantile ratio)': 'PSRA-QR',
        'v1 ED-accel upper-tail': 'v1 ED-accel rule',
        'OLS b56+ED (upper)': 'OLS b56+ED (upper)',
        'QR b56+ED': 'QR b56+ED',
        'Rumack seasonal PIT (w+/-3)': 'Rumack seasonal PIT',
        'Rumack global PIT': 'Rumack global PIT',
        'ACI asymmetric (pooled, nested)': 'ACI asymmetric',
        'ACI symmetric (pooled, nested)': 'ACI symmetric',
    }
    sub = df_b.set_index('arm').loc[keep].reset_index()
    ys = np.arange(len(sub))[::-1]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.1), gridspec_kw={'width_ratios': [1.0, 1.0, 1.1]})

    for ax, col_e, col_l, col_h, title, xlabel in [
        (ax1, 'log_est', 'log_lo', 'log_hi', 'A. Log-WIS change (95% CI)', 'Log-WIS change'),
        (ax2, 'cnt_est', 'cnt_lo', 'cnt_hi', 'B. Count-WIS change (95% CI)', 'Count-WIS change'),
    ]:
        for y, (_, row) in zip(ys, sub.iterrows()):
            is_psra = row['arm'].startswith('PSRA')
            col = '#1f4e79' if row['arm'] == 'PSRA (exact WIS)' else ('#2a9d8f' if is_psra else '#555555')
            ax.plot([row[col_l], row[col_h]], [y, y], color=col, lw=1.8)
            ax.plot(row[col_e], y, 'o', color=col, ms=5.5)
        ax.axvline(0, color='#111111', lw=0.8, ls='--')
        ax.set_yticks(ys)
        if ax is ax1:
            ax.set_yticklabels([short[a] for a in sub['arm']])
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', ls=':', alpha=0.5)

    # Panel C: well-separated labels with subtle arrows where points cluster
    frontier_arms = [
        ('PSRA (exact WIS)', 'PSRA', '#1f4e79', (8, 12)),
        ('PSRA-QR (quantile ratio)', 'PSRA-QR', '#2a9d8f', (18, -14)),
        ('v1 ED-accel upper-tail', 'v1 ED-accel rule', '#444444', (8, 3)),
        ('OLS b56+ED (upper)', 'OLS (upper)', '#8c564b', (-52, 8)),
        ('QR b56+ED', 'QR b56+ED', '#d95f02', (-64, -4)),
        ('Rumack seasonal PIT (w+/-3)', 'Rumack PIT', '#c0392b', (-70, 0)),
        ('ACI symmetric (pooled, nested)', 'ACI sym.', '#444444', (8, 2)),
    ]
    for arm, lbl, col, offset in frontier_arms:
        r_arm = df_b[df_b['arm'] == arm].iloc[0]
        gain = -r_arm['pre_log']
        cost = r_arm['post_log']
        ax3.scatter(cost, gain, color=col, s=60 if 'PSRA' in lbl else 42, zorder=4)
        need_arrow = lbl in ('PSRA', 'PSRA-QR', 'OLS (upper)')
        ax3.annotate(
            lbl, (cost, gain), xytext=offset, textcoords='offset points',
            fontsize=8.2, fontweight='bold' if lbl == 'PSRA' else 'normal', color=col,
            arrowprops=dict(arrowstyle='-', color=col, lw=0.8, alpha=0.7) if need_arrow else None,
        )
    ax3.set_xlim(-0.006, 0.082)
    ax3.axvline(0, color='#333333', ls=':', lw=0.8)
    ax3.axhline(0, color='#333333', ls=':', lw=0.8)
    ax3.set_xlabel('Post-peak log-WIS change (+ = cost)')
    ax3.set_ylabel('Peak-adjacent log-WIS gain (−Δ)')
    ax3.set_title('C. Peak gain vs. post-peak cost', loc='left', fontweight='bold')
    ax3.grid(ls=':', alpha=0.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG / 'fig3_baselines.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def fig4_ablation_and_shift() -> None:
    df_ab = pd.read_csv(RES / 'ablation.csv')
    later = json.loads((RES / 'later_2026_and_realtime.json').read_text(encoding='utf-8'))

    # Larger figure canvas & crisp 9pt text so PDF rendering matches Fig 1-3 legibility
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.2), gridspec_kw={'width_ratios': [1.05, 1.0, 1.0]})

    ab_keep = [
        ('PSRA (exact WIS + ED switch)', 'PSRA (full)'),
        ('PSRA-QR + ED', 'PSRA-QR'),
        ('Seasonal table only (exact WIS, no ED)', 'Seasonal only'),
        ('ED-sign only (0.35 up / 0.70 down)', 'ED-sign 0.35/0.70'),
        ('Constant lambda = 0.40 (no table, no ED)', r'Constant $\lambda$=0.40'),
        ('PSRA without zero-floor reflection', 'No zero-floor'),
    ]
    ab_rows = []
    for key, lbl in ab_keep:
        m = df_ab[df_ab['variant'].str.contains('quantile ratio')] if key == 'PSRA-QR + ED' else df_ab[df_ab['variant'] == key]
        row = m.iloc[0]
        ab_rows.append((lbl, row['log_est'], row['log_lo'], row['log_hi']))

    ys1 = np.arange(len(ab_rows))[::-1]
    for y, (lbl, est, lo, hi) in zip(ys1, ab_rows):
        c = '#1f4e79' if 'full' in lbl else '#4f7496'
        ax1.plot([lo, hi], [y, y], color=c, lw=1.9)
        ax1.plot(est, y, 'o', color=c, ms=5.8)
    ax1.axvline(0, color='#222222', ls='--', lw=0.8)
    ax1.set_yticks(ys1)
    ax1.set_yticklabels([r[0] for r in ab_rows], fontsize=8.8)
    ax1.set_xticks([-0.03, -0.02, -0.01, 0.00])
    ax1.set_xlabel('Log-WIS change (95% CI)', fontsize=9.2)
    ax1.set_title('A. Bidirectional ablation', loc='left', fontweight='bold', fontsize=10.5)
    ax1.grid(axis='x', ls=':', alpha=0.5)

    r26_map = {x['label']: x for x in later['results_2026']}
    k26 = [
        ('PSRA (raw, 2026-27)', 'PSRA raw'),
        ('PSRA + intensity guard (>1.5x cal-max)', 'Intensity guard'),
        ('PSRA + coverage guard (recent >=0.97)', 'Coverage guard'),
        ('v1 ED-accel rule (2026-27)', 'v1 ED-accel rule'),
        ('Rumack seasonal PIT (2026-27)', 'Rumack PIT'),
    ]
    ys2 = np.arange(len(k26))[::-1]
    for y, (key, lbl) in zip(ys2, k26):
        x = r26_map[key]
        c = '#c0392b' if 'Rumack' in lbl else ('#2a9d8f' if 'guard' in lbl else '#1f4e79')
        ax2.plot([x['cnt_lo'], x['cnt_hi']], [y, y], color=c, lw=1.9)
        ax2.plot(x['cnt_est'], y, 'o', color=c, ms=5.8)
    ax2.axvline(0, color='#222222', ls='--', lw=0.8)
    ax2.set_yticks(ys2)
    ax2.set_yticklabels([k[1] for k in k26], fontsize=8.8)
    ax2.set_xlabel('2026–27 count-WIS Δ (95% CI)', fontsize=9.2)
    ax2.set_title('B. 2026–27 & shift guards', loc='left', fontweight='bold', fontsize=10.5)
    ax2.grid(axis='x', ls=':', alpha=0.5)

    lrt = later['lag_and_realtime']
    lrt_short = [
        '2023–26, 7d lag',
        '2023–26, 14d lag',
        '2023–26, 14d (QR)',
        '2025–26, final ED',
        '2025–26, RT ED',
        '2025–26, RT (QR)',
    ]
    ys3 = np.arange(len(lrt))[::-1]
    for y, item in zip(ys3, lrt):
        c = '#2a9d8f' if 'real-time' in item['label'] else '#1f4e79'
        ax3.plot([item['log_lo'], item['log_hi']], [y, y], color=c, lw=1.9)
        ax3.plot(item['log_est'], y, 'o', color=c, ms=5.8)
    ax3.axvline(0, color='#222222', ls='--', lw=0.8)
    ax3.set_yticks(ys3)
    ax3.set_yticklabels(lrt_short, fontsize=8.8)
    ax3.set_xticks([-0.04, -0.03, -0.02, -0.01, 0.00])
    ax3.set_xlabel('Log-WIS change (95% CI)', fontsize=9.2)
    ax3.set_title('C. 14d lag & real-time ED', loc='left', fontweight='bold', fontsize=10.5)
    ax3.grid(axis='x', ls=':', alpha=0.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG / 'fig4_ablation_and_shift.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def fig5_sensitivity() -> None:
    df_s = pd.read_csv(RES / 'sensitivity.csv')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))

    markers = {50: 'o', 100: 's', 200: '^'}
    colors = {0.60: '#7570b3', 0.65: '#2a9d8f', 0.70: '#1f4e79'}
    ks = sorted(df_s['k'].unique())
    x_map = {k: i for i, k in enumerate(ks)}
    # Clean horizontal dodge so marker shapes for n_min in {50, 100, 200} separate crisply
    mn_off = {50: -0.10, 100: 0.0, 200: +0.10}
    ld_off = {0.60: -0.025, 0.65: 0.0, 0.70: +0.025}

    for ld in sorted(df_s['lambda_down'].unique()):
        for mn in sorted(df_s['n_min'].unique()):
            sub = df_s[(df_s['lambda_down'] == ld) & (df_s['n_min'] == mn)].sort_values('k')
            xs = [x_map[k] + mn_off[mn] + ld_off[ld] for k in sub['k']]
            lbl = rf'$\lambda_{{\mathrm{{down}}}}={ld:.2f}$' if mn == 100 else None
            ax1.plot(xs, sub['pooled_log'], marker=markers[mn], color=colors[ld], lw=1.1, ms=5.0, alpha=0.88, label=lbl)
            ax2.plot(xs, sub['pooled_cnt'], marker=markers[mn], color=colors[ld], lw=1.1, ms=5.0, alpha=0.88)

    # Marker legend in Panel B for n_min
    for mn, mk in markers.items():
        ax2.plot([], [], marker=mk, color='#333333', ls='none', ms=5.5, label=rf'$n_{{\min}}={mn}$')

    for ax, ylabel, title in [
        (ax1, 'Pooled log-WIS change', 'A. Sensitivity on log-WIS (36 configs)'),
        (ax2, 'Pooled count-WIS change', 'B. Sensitivity on count-WIS (36 configs)'),
    ]:
        ax.axhline(0, color='#222222', ls='--', lw=0.8)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f'k = {k}' for k in ks])
        ax.set_xlabel('Calendar window half-width (weeks)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.grid(ls=':', alpha=0.5)
    ax1.legend(frameon=False, loc='center right', title='Decline target')
    ax2.legend(frameon=False, loc='center right', title='Minimum calibration n')

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / 'fig5_sensitivity.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    fig1_diagnostic()
    fig2_mechanism()
    fig3_baselines()
    fig4_ablation_and_shift()
    fig5_sensitivity()
    print(f'Generated 5 refined figures in {FIG}')


if __name__ == '__main__':
    main()
