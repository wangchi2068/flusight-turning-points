"""Three-panel diagnostic, rebuilt with separated positive/negative stacks and causal gate.

A. Season-level causal lag-1 gate decomposition: weighted contribution of each
   phase to the mean WIS change at tau = 0.20 (from out/diag3_A.json).
B. Realised log error and the 56-day bias estimate by forecast horizon.
C. The causal online-scale and additive-quantile arms on the coverage-WIS plane.

Output: FLUSIGHT_FIGS/diag-three-checks.png and figures/diag-three-checks.png.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from paths import P, F

for c in ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei', 'Microsoft YaHei', 'SimHei']:
    if c in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams['font.family'] = c
        break
plt.rcParams['axes.unicode_minus'] = False
NAVY = '#1E3A5F'; RUST = '#C85A32'; GREEN = '#2E6F5E'; GREY = '#64748B'; GOLD = '#9A6E42'

DIAG = json.load(open(P('out/diag3_A.json')))
CA = json.load(open(P('out/causal_aci_tables.json')))
SENS = json.load(open(P('out/sensitivity.json')))

fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.5), gridspec_kw={'width_ratios': [1.15, 1, 1.15]})

# ---- A: separate positive and negative stacks so bars never overlap ----
PH = ['turn_peak', 'post_peak', 'turn_trough', 'shoulder', 'stable']
LBL = ['峰前', '峰后', '谷底', '肩部', '稳定']
COL = [NAVY, RUST, GREEN, GOLD, GREY]
seasons = [2023, 2024, 2025]
pos_bot = np.zeros(len(seasons))
neg_bot = np.zeros(len(seasons))
totals = np.zeros(len(seasons))

for ph, lab, c in zip(PH, LBL, COL):
    vals = []
    for y in seasons:
        rows = [r for r in DIAG if r['season'] == y]
        N = sum(r['n'] for r in rows)
        v = sum(r['contrib'] * r['n'] for r in rows if r['phase'] == ph) / N
        vals.append(v)
    vals = np.array(vals)
    pos_v = np.where(vals >= 0, vals, 0.0)
    neg_v = np.where(vals < 0, vals, 0.0)
    totals += vals
    # Plot positive and negative portions with shared legend label once
    ax[0].bar(np.arange(3), pos_v, bottom=pos_bot, color=c, label=lab, width=.56)
    ax[0].bar(np.arange(3), neg_v, bottom=neg_bot, color=c, width=.56)
    pos_bot += pos_v
    neg_bot += neg_v

for i, v in enumerate(totals):
    top_y = pos_bot[i]
    ax[0].text(i, top_y + 0.8, f'总计 {v:+.1f}', ha='center', va='bottom',
               fontsize=9.5, color=RUST if v > 0 else NAVY, fontweight='bold')
ax[0].axhline(0, color='#0F172A', lw=1)
ax[0].set_xticks(np.arange(3)); ax[0].set_xticklabels(['2023–24', '2024–25', '2025–26'])
ax[0].set_ylim(min(-9.0, neg_bot.min() - 2.5), max(30.0, pos_bot.max() + 4.5))
ax[0].set_ylabel('因果门控 ΔWIS 的分相位贡献')
ax[0].set_title('A  滞后 1 周门控在三季均为净亏损', loc='left', fontsize=10.5, color=NAVY)
ax[0].legend(frameon=False, fontsize=8, ncol=3, loc='upper left')

# ---- B ----
H = pd.DataFrame(SENS['B_horizon'])
x = np.arange(4)
ax[1].plot(x, H.median_r, marker='o', color=RUST, lw=1.8, label='实际误差 r')
ax[1].plot(x, H.median_b56, marker='s', color=NAVY, lw=1.8, label='b56 估计')
ax[1].set_xticks(x); ax[1].set_xticklabels([f'h={int(h)}' for h in H.horizon])
ax[1].set_ylabel('对数尺度偏差')
ax[1].set_title('B  误差随预测期上升,固定窗口的估计却在缩小', loc='left', fontsize=10.5, color=NAVY)
ax[1].legend(frameon=False, fontsize=8.5, loc='upper left')

# ---- C ----
pts = [
    ('原始', 0.504, 253.1, GREY, 'o'),
    ('对称 γ=0.05', CA['scalar_0.05']['turn_peak']['cov'], CA['scalar_0.05']['turn_peak']['wis'], NAVY, 'o'),
    ('对称 γ=0.15', CA['scalar_0.15']['turn_peak']['cov'], CA['scalar_0.15']['turn_peak']['wis'], NAVY, 'o'),
    ('对称 γ=0.30', CA['scalar_0.3']['turn_peak']['cov'], CA['scalar_0.3']['turn_peak']['wis'], NAVY, 'o'),
    ('双尺度 γ=0.30', CA['two_0.3']['turn_peak']['cov'], CA['two_0.3']['turn_peak']['wis'], GOLD, 's'),
    ('逐分位 γ=0.30', CA['quant_0.3']['turn_peak']['cov'], CA['quant_0.3']['turn_peak']['wis'], GREEN, 'D'),
    ('无锚定分位 γ=0.30', CA['add_quant_0.3']['turn_peak']['cov'], CA['add_quant_0.3']['turn_peak']['wis'], '#7C3AED', '^'),
    ('对数位置', 0.827, 165.4, RUST, '*'),
]
for lab, cov, wis, c, mk in pts:
    ax[2].scatter(cov, wis, color=c, marker=mk, s=120 if mk == '*' else 60, zorder=4)
offs = [(6, 6), (6, 6), (6, 6), (-22, 10), (-72, -10), (8, 5), (-48, -16), (-36, -15)]
for (lab, cov, wis, c, mk), off in zip(pts, offs):
    ax[2].annotate(lab, (cov, wis), textcoords='offset points', xytext=off, fontsize=7.8, color=c)
ax[2].axhline(253.1, color=GREY, ls=':', lw=.9)
ax[2].set_xlim(0.46, 0.90); ax[2].set_ylim(148, 268)
ax[2].set_xlabel('95% 覆盖率'); ax[2].set_ylabel('WIS')
ax[2].set_title('C  放开中位数可降 WIS,但代价移至峰后', loc='left', fontsize=10.5, color=NAVY)

for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.tight_layout()
repo_diag = Path(__file__).resolve().parent.parent / 'figures' / 'diag-three-checks.png'
for out_p in {Path(F('diag-three-checks.png')), repo_diag}:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_p), dpi=220, facecolor='white', bbox_inches='tight')
print('saved diag-three-checks.png')
