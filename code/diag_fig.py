"""Three-panel diagnostic, rebuilt so every point is labelled.

A. Season-level gate decomposition: the weighted contribution of each phase to
   the mean WIS change at tau = 0.20.
B. Realised log error and the two bias estimates by forecast horizon.
C. The online-scale arms on the coverage-WIS plane, using the causal run
   (the earlier figure mixed the full-timeline scalar variant with the
   per-horizon one and left several points unlabelled).

Output: /workspace/out/diag-three-checks.png and figures/diag-three-checks.png.
"""
from paths import P, F

import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for c in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei']:
    if c in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams['font.family'] = c
        break
plt.rcParams['axes.unicode_minus'] = False
NAVY = '#1E3A5F'; RUST = '#C85A32'; GREEN = '#2E6F5E'; GREY = '#64748B'; GOLD = '#B08968'

DIAG = json.load(open(P('out/diag3_A.json')))
CA = json.load(open(P('out/causal_aci_tables.json')))
SENS = json.load(open(P('out/sensitivity.json')))
REV = pd.read_pickle(P('out/rev.pkl'))

fig, ax = plt.subplots(1, 3, figsize=(15.4, 4.4), gridspec_kw={'width_ratios': [1.15, 1, 1.1]})

# ---- A ----
PH = ['turn_peak', 'post_peak', 'turn_trough', 'shoulder', 'stable']
LBL = ['峰前', '峰后', '谷底', '肩部', '稳定']
COL = [NAVY, RUST, GREEN, GOLD, GREY]
seasons = [2023, 2024, 2025]
bottom = np.zeros(len(seasons)); totals = []
for ph, lab, c in zip(PH, LBL, COL):
    vals = []
    for y in seasons:
        rows = [r for r in DIAG if r['season'] == y]
        N = sum(r['n'] for r in rows)
        v = sum(r['contrib'] * r['n'] for r in rows if r['phase'] == ph) / N
        vals.append(v)
    vals = np.array(vals)
    ax[0].bar(np.arange(3), vals, bottom=bottom, color=c, label=lab, width=.58)
    bottom += vals
totals = bottom
for i, v in enumerate(totals):
    ax[0].text(i, v + (0.7 if v >= 0 else -0.7), f'{v:+.1f}', ha='center',
               va='bottom' if v >= 0 else 'top',
               fontsize=10, color=RUST if v > 0 else NAVY)
ax[0].axhline(0, color='#0F172A', lw=1)
ax[0].set_xticks(np.arange(3)); ax[0].set_xticklabels(['2023–24', '2024–25', '2025–26'])
ax[0].set_ylim(-18.5, 3.2)
ax[0].set_ylabel('门控 ΔWIS 的分相位贡献')
ax[0].set_title('A  2025–26 的净亏来自峰后误触发', loc='left', fontsize=11, color=NAVY)
ax[0].legend(frameon=False, fontsize=8, ncol=2, loc='lower left')

# ---- B ----
H = pd.DataFrame(SENS['B_horizon'])
x = np.arange(4)
ax[1].plot(x, H.median_r, marker='o', color=RUST, lw=1.8, label='实际误差 r')
ax[1].plot(x, H.median_b56, marker='s', color=NAVY, lw=1.8, label='b56 估计')
ax[1].set_xticks(x); ax[1].set_xticklabels([f'h={int(h)}' for h in H.horizon])
ax[1].set_ylabel('对数尺度偏差')
ax[1].set_title('B  误差随预测期上升,固定窗口的估计却在缩小', loc='left', fontsize=11, color=NAVY)
ax[1].legend(frameon=False, fontsize=8.5, loc='upper left')

# ---- C ----
tp = CA['scalar_0.05']['turn_peak']
pts = [
    ('原始', 0.504, 253.1, GREY, 'o'),
    ('对称 γ=0.05', CA['scalar_0.05']['turn_peak']['cov'], CA['scalar_0.05']['turn_peak']['wis'], NAVY, 'o'),
    ('对称 γ=0.15', CA['scalar_0.15']['turn_peak']['cov'], CA['scalar_0.15']['turn_peak']['wis'], NAVY, 'o'),
    ('对称 γ=0.30', CA['scalar_0.3']['turn_peak']['cov'], CA['scalar_0.3']['turn_peak']['wis'], NAVY, 'o'),
    ('双尺度 γ=0.30', CA['two_0.3']['turn_peak']['cov'], CA['two_0.3']['turn_peak']['wis'], GOLD, 's'),
    ('逐分位 γ=0.30', CA['quant_0.3']['turn_peak']['cov'], CA['quant_0.3']['turn_peak']['wis'], GREEN, 'D'),
    ('对数位置', 0.827, 165.4, RUST, '*'),
]
for lab, cov, wis, c, mk in pts:
    ax[2].scatter(cov, wis, color=c, marker=mk, s=110 if mk == '*' else 60, zorder=4)
ax[2].annotate('原始', (0.504, 253.1), textcoords='offset points', xytext=(8, 6), fontsize=8, color=GREY)
ax[2].annotate('对称 γ=0.05', (pts[1][1], pts[1][2]), textcoords='offset points', xytext=(6, 8), fontsize=8, color=NAVY)
ax[2].annotate('γ=0.15', (pts[2][1], pts[2][2]), textcoords='offset points', xytext=(6, -13), fontsize=8, color=NAVY)
ax[2].annotate('γ=0.30', (pts[3][1], pts[3][2]), textcoords='offset points', xytext=(-4, 11), fontsize=8, color=NAVY)
ax[2].annotate('双尺度 γ=0.30', (pts[4][1], pts[4][2]), textcoords='offset points', xytext=(6, -18), fontsize=8, color=GOLD)
ax[2].annotate('逐分位 γ=0.30', (pts[5][1], pts[5][2]), textcoords='offset points', xytext=(6, 4), fontsize=8, color=GREEN)
ax[2].annotate('对数位置', (0.827, 165.4), textcoords='offset points', xytext=(-52, 6), fontsize=8, color=RUST)
ax[2].axhline(253.1, color=GREY, ls=':', lw=.9)
ax[2].set_xlim(0.46, 0.87)
ax[2].set_xlabel('95% 覆盖率'); ax[2].set_ylabel('WIS')
ax[2].set_title('C  加宽沿曲线走,平移换到另一条', loc='left', fontsize=11, color=NAVY)

for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.tight_layout()
for out in [F('diag-three-checks.png'),
            F('diag-three-checks.png')]:
    fig.savefig(out, dpi=220, facecolor='white', bbox_inches='tight')
print('saved')
