"""Manuscript figures 1-8, English labels, regenerated from saved outputs.

Every panel is drawn from files already produced by the chain:
  out/recal.pkl, out/rev.pkl, out/rev_summary.json, out/table4.json,
  out/rev2_lambda.csv, out/rev2_horizon.csv, out/rev_per_model.csv,
  out/causal_aci_tables.json, out/leading_ed.json,
  hub/target-data/target-hospital-admissions.csv.

Usage:  python3 code/figs_manuscript.py [outdir]     (default FLUSIGHT_FIGS/en)
"""
from paths import P, F

import os, sys, json
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = sys.argv[1] if len(sys.argv) > 1 else F('en')
os.makedirs(OUT, exist_ok=True)

plt.rcParams['axes.unicode_minus'] = True
plt.rcParams['font.family'] = 'DejaVu Sans'
NAVY = '#1E3A5F'; RUST = '#C85A32'; GREEN = '#2E6F5E'; GREY = '#64748B'; GOLD = '#9A6E42'

rec = pd.read_pickle(P('out/recal.pkl'))
rev = pd.read_pickle(P('out/rev.pkl'))
R = json.load(open(P('out/rev_summary.json')))
CA = json.load(open(P('out/causal_aci_tables.json')))
ED = json.load(open(P('out/leading_ed.json')))
T4 = json.load(open(P('out/table4.json')))
LAM = pd.read_csv(P('out/rev2_lambda.csv'))
HOR = pd.read_csv(P('out/rev2_horizon.csv'))
PER = pd.read_csv(P('out/rev_per_model.csv'))
truth = pd.read_csv(P('hub/target-data/target-hospital-admissions.csv'),
                    parse_dates=['date'])
truth['location'] = truth.location.astype(str)
ev = pd.read_csv(P('out/events.csv'), parse_dates=['event_date'])

e = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)]
er = rec[(rec.model == 'FluSight-ensemble') & (rec.location != 'US') & (rec.season < 2026)]
PH = ['turn_peak', 'post_peak', 'turn_trough', 'stable']
PL = ['Pre-peak', 'Post-peak', 'Trough', 'Stable']


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)


# ---------------- Figure 1: anatomy of the failure ----------------
sub = truth[truth.location != 'US']
agg = sub[(sub.date >= '2023-08-01') & (sub.date < '2026-08-01')].groupby('date').value.sum().reset_index()
fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={'width_ratios': [1.55, 1]})
ax[0].plot(agg.date, agg.value, color=NAVY, lw=1.6, label='Admissions, 52 jurisdictions (sum)')
ue = ev[(ev.location != 'US') & (ev.season >= 2023) & (ev.season < 2026) & (ev.type == 'peak')]
cnt = ue.groupby('event_date').size()
ax2 = ax[0].twinx()
ax2.bar(cnt.index, cnt.values, width=5, color=RUST, alpha=.55, label='Jurisdictions with a season peak')
ax2.set_ylabel('Jurisdictions peaking in the week', color=RUST)
ax2.set_ylim(0, max(55, cnt.max() * 1.25)); ax[0].set_ylim(bottom=0)
ax2.spines['top'].set_visible(False)
ax[0].set_title('A  Admissions of the analysis panel and timing of the 168 season peaks',
                loc='left', fontsize=10.5, color=NAVY)
ax[0].set_ylabel('Weekly admissions')
ax[0].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax[0].tick_params(axis='x', labelsize=8.5)
ax[0].grid(axis='y', color='#E2E8F0', lw=.7); ax[0].set_axisbelow(True)
for s in ['top', 'right']:
    ax[0].spines[s].set_visible(False)

subs = [er[(er.phase == 'turn') & (er.type == 'peak')],
        er[(er.phase == 'turn') & (er.type == 'trough')], er[er.phase == 'stable']]
comp = np.array([[s.orig_wis_width.sum(), s.orig_wis_pen_above.sum(),
                  s.orig_wis_pen_below.sum(),
                  s.orig_wis.sum() - (s.orig_wis_width.sum() + s.orig_wis_pen_above.sum()
                                      + s.orig_wis_pen_below.sum())] for s in subs])
comp = comp / comp.sum(1, keepdims=True)
bot = np.zeros(3)
for j, (lab, c) in enumerate(zip(['Width', 'Underprediction (obs above upper)',
                                  'Overprediction (obs below lower)', 'Median term'],
                                 [GREY, RUST, GREEN, '#CBD5E1'])):
    ax[1].bar(['Pre-peak', 'Trough', 'Stable'], comp[:, j], bottom=bot, color=c,
              label=lab, width=.58)
    bot += comp[:, j]
for i in range(3):
    ax[1].text(i, 1.02, f'n={len(subs[i]):,}', ha='center', fontsize=8.5, color=GREY)
ax[1].set_ylim(0, 1.10); ax[1].set_ylabel('Share of WIS')
ax[1].set_title('B  Where the WIS loss comes from', loc='left', fontsize=10.5, color=NAVY)
ax[1].legend(frameon=False, fontsize=7.8, loc='upper center',
             bbox_to_anchor=(0.5, -0.12), ncol=2)
for s in ['top', 'right']:
    ax[1].spines[s].set_visible(False)
fig.tight_layout(); save(fig, 'fig1-failure')


# ---------------- Figure 2: calibration by phase ----------------
aci_cov = {p: CA['scalar_0.05'][p]['cov'] for p in PH}
fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={'width_ratios': [1.35, 1]})
V = [('orig', 'Original', GREY), ('addshift', 'Fixed-width shift', GOLD),
     ('logshift', 'Log-location shift', NAVY)]
x = np.arange(4); w = .2
for k, (v, lab, c) in enumerate(V):
    vals = [e[e.ph4 == p][f'{v}_cov95'].mean() for p in PH]
    ax[0].bar(x + (k - 1.5) * w, vals, w, color=c, label=lab)
ax[0].bar(x + 1.5 * w, [aci_cov[p] for p in PH], w, color=GREEN,
          label='Online scale (single-level, ACI-like)')
ax[0].axhline(.95, color='#0F172A', ls='--', lw=1)
ax[0].text(0.02, .965, 'nominal 95%', fontsize=8, color='#0F172A')
ax[0].set_xticks(x); ax[0].set_xticklabels(PL); ax[0].set_ylim(0, 1.05)
ax[0].set_ylabel('Empirical coverage of the 95% interval')
ax[0].legend(frameon=False, fontsize=8, ncol=4, loc='upper center',
             bbox_to_anchor=(0.5, -0.13))
ax[0].set_title('A  Coverage by phase, four treatments (subnational)', loc='left',
                fontsize=10.5, color=NAVY)
for s in ['top', 'right']:
    ax[0].spines[s].set_visible(False)

rows = []
for p, plab in [('turn_peak', 'Pre-peak'), ('post_peak', 'Post-peak')]:
    for corr, lab, c in [('Fixed-width, additive', 'Fixed-width shift', GOLD),
                         ('Log-location', 'Log-location shift', NAVY),
                         ('Online scale (ACI-style)', 'Online scale (ACI-like)', GREEN)]:
        row = next(r for r in T4['rows'] if r['phase'] == plab and r['correction'] == corr)
        est, ci = row['d_wis'], row['d_wis_ci']
        base = e[e.ph4 == p].orig_wis.mean()
        rows.append((f'{plab} · {lab}', 100 * est / base, 100 * ci[0] / base,
                     100 * ci[1] / base, c))
rows = rows[::-1]; y = np.arange(len(rows))
for i, (lab, v, lo, hi, c) in enumerate(rows):
    ax[1].plot([lo, hi], [i, i], color=c, lw=1.8)
    ax[1].scatter([v], [i], color=c, s=44, zorder=4)
ax[1].axvline(0, color='#0F172A', lw=1)
ax[1].set_yticks(y); ax[1].set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax[1].set_xlabel('WIS change relative to the original forecast (%)')
ax[1].set_title('B  Paired differences and cluster-bootstrap intervals', loc='left',
                fontsize=10.5, color=NAVY)
for s in ['top', 'right']:
    ax[1].spines[s].set_visible(False)
ax[1].grid(axis='x', color='#E2E8F0', lw=.7); ax[1].set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig2-calibration')


# ---------------- Figure 3: log-WIS decomposition ----------------
def _c(v):
    r = LAM[(LAM.phase == 'turn_peak') & (LAM.variant == v)].iloc[0]
    return [r['med'], r['width'], r['below'], r['above']]
comp = {'orig': _c('orig'), 'logshift': _c('logshift')}
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={'width_ratios': [1.05, 1.1]})
labels = ['Median', 'Width', 'Below bound', 'Above bound']; cols = [GREY, GREEN, GOLD, RUST]
x = np.arange(2); bot = np.zeros(2)
for i, (lab, c) in enumerate(zip(labels, cols)):
    v = np.array([comp['orig'][i], comp['logshift'][i]])
    ax[0].bar(x, v, bottom=bot, color=c, width=.48, label=lab, edgecolor='white', lw=.6)
    for j in range(2):
        if v[j] > .05:
            ax[0].text(x[j], bot[j] + v[j] / 2, f'{v[j]:.3f}', ha='center',
                       va='center', fontsize=8, color='white', fontweight='bold')
    bot += v
for j in range(2):
    ax[0].text(x[j], bot[j] + .012, f'{bot[j]:.3f}', ha='center', fontsize=9,
               color=NAVY, fontweight='bold')
ax[0].set_xticks(x); ax[0].set_xticklabels(['Original', 'Log-location'], fontsize=9.5)
ax[0].set_ylabel('Log WIS component', fontsize=9.5); ax[0].set_ylim(0, .64); ax[0].set_xlim(-0.45, 1.55)
ax[0].legend(frameon=False, fontsize=8.2, ncol=2, loc='upper right')
w_o = comp['orig'][1]; w_s = comp['logshift'][1]
# Place width annotation cleanly in the empty space above the Log-location bar / middle gap
ax[0].annotate(f'Width term\n{w_o:.4f} → {w_s:.4f}\n(unchanged)',
               xy=(0.76, .085), xytext=(0.50, .38), ha='center', fontsize=8.0,
               color=GREEN, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CBD5E1', lw=0.7, alpha=0.95),
               arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.0, connectionstyle='arc3,rad=-0.15'))
ax[0].set_title('A  Log-scale WIS components (pre-peak)',
                loc='left', fontsize=10.5, color=NAVY)

for ph, lab, c, mk in [('turn_peak', 'Pre-peak', RUST, 'o'),
                       ('post_peak', 'Post-peak', GREY, 's')]:
    s = LAM[(LAM.phase == ph) & LAM.lam.notna()].sort_values('lam')
    ax[1].plot(s['cov'], s['lwis'], marker=mk, color=c, lw=1.8, ms=5, label=lab)
    for _, r in s.iterrows():
        if r.lam in (1.0, 1.4):
            if ph == 'turn_peak' and r.lam == 1.4:
                off = (-5, 9); ha = 'center'
            elif ph == 'post_peak':
                off = (4, 7); ha = 'left'
            else:
                off = (-6, 8); ha = 'left'
            ax[1].annotate(f'λ={r.lam:g}', (r['cov'], r['lwis']),
                           textcoords='offset points', xytext=off, ha=ha,
                           fontsize=8.2, color=c)
ax[1].set_ylim(0.305, 0.66)
ax[1].set_xlabel('95% coverage', fontsize=9.5); ax[1].set_ylabel('Log WIS', fontsize=9.5)
ax[1].legend(frameon=False, fontsize=8.5, loc='lower left')
ax[1].set_title('B  Log-width multiplier λ around shifted centre', loc='left',
                fontsize=10.5, color=NAVY)
for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.tight_layout(); save(fig, 'fig3-decomposition')


# ---------------- Figure 4: frontier and alternatives ----------------
fr = R['frontier']; fig, ax = plt.subplots(figsize=(6.8, 4.7))
for lab, c, mk in [('turn_peak', NAVY, 'o'), ('stable', GREEN, 's')]:
    a = np.array(fr[lab])
    ax.plot(a[:, 2], a[:, 1], color=c, lw=1.8, marker=mk, ms=3.5,
            label='Pre-peak' if lab == 'turn_peak' else 'Stable')
    i = np.argmin(np.abs(a[:, 0] - 1.0))
    ax.scatter(a[i, 2], a[i, 1], s=95, facecolor='white', edgecolor=c, lw=1.8, zorder=5)
    ax.annotate('λ=1', (a[i, 2], a[i, 1]), textcoords='offset points',
                xytext=(-24, -15) if lab == 'turn_peak' else (-28, 13),
                ha='left' if lab == 'turn_peak' else 'right', fontsize=8.5, color=c)
    target_cov = 0.95 if lab == 'turn_peak' else R['stable']['orig']['cov95']
    j = np.argmin(np.abs(a[:, 2] - target_cov))
    ax.scatter(a[j, 2], a[j, 1], marker='*', s=150, color=GOLD, zorder=6)
    ax.annotate(f'λ={a[j,0]:.2f}', (a[j, 2], a[j, 1]), textcoords='offset points',
                xytext=(-36, 12) if lab == 'turn_peak' else (-3, 13),
                ha='left' if lab == 'turn_peak' else 'right', fontsize=8.2, color=GOLD,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))

tp = R['turn_peak']
st0 = R['stable']['orig']
# Pre-peak original
ax.scatter(tp['orig']['cov95'], tp['orig']['wis'], s=65, color=RUST, zorder=5)
ax.annotate('Original (pre-peak)', (tp['orig']['cov95'], tp['orig']['wis']),
            textcoords='offset points', xytext=(-18, 10), fontsize=8.2, color=RUST)
# Stable original (explicitly referenced in caption!)
ax.scatter(st0['cov95'], st0['wis'], s=65, marker='s', color=RUST, zorder=5)
ax.annotate('Original (stable)', (st0['cov95'], st0['wis']),
            textcoords='offset points', xytext=(-108, -14), fontsize=8.2, color=RUST,
            arrowprops=dict(arrowstyle='->', color=RUST, lw=0.8, shrinkA=2, shrinkB=4))
# Causal Online scale (ACI-like, gamma=0.05)
ax.scatter(CA['scalar_0.05']['turn_peak']['cov'], CA['scalar_0.05']['turn_peak']['wis'],
           s=80, marker='D', color=GREEN, zorder=5)
ax.annotate('Online scale (ACI-like)', (CA['scalar_0.05']['turn_peak']['cov'],
                                         CA['scalar_0.05']['turn_peak']['wis']),
            textcoords='offset points', xytext=(10, 4), fontsize=8.2, color=GREEN)
# Fixed-width shift
ax.scatter(tp['addshift']['cov95'], tp['addshift']['wis'], s=80, marker='P',
           color=GOLD, zorder=5)
ax.annotate('Fixed-width shift', (tp['addshift']['cov95'], tp['addshift']['wis']),
            textcoords='offset points', xytext=(10, -4), fontsize=8.2, color=GOLD)

ax.set_ylim(15, 340)
ax.axvline(.95, color='#0F172A', ls='--', lw=.9)
ax.text(.954, 330, '0.95', fontsize=8, va='top')
ax.text(.02, .03, 'Curves: log-location shift with log-width factor λ', transform=ax.transAxes,
        fontsize=7.8, color=GREY)
ax.set_xlabel('Empirical coverage of the 95% interval')
ax.set_ylabel('Mean WIS (subnational)')
ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(color='#E2E8F0', lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig4-frontier')


# ---------------- Figure 5: horizon breakdown ----------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
w = .36; x = np.arange(len(HOR))
ax[0].bar(x - w / 2, HOR['cov'], w, color=GREY, label='Original')
ax[0].bar(x + w / 2, HOR['cov_corr'], w, color=NAVY, label='Log-location')
ax[0].axhline(.95, color=RUST, ls='--', lw=1)
ax[0].text(.02, .96, 'nominal 95%', fontsize=7.5, color=RUST,
           transform=ax[0].get_yaxis_transform())
ax[0].set_xticks(x); ax[0].set_xticklabels([f'h={int(h)}' for h in HOR.horizon])
ax[0].set_ylim(0, 1.03); ax[0].set_ylabel('95% coverage', fontsize=9)
ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center',
             bbox_to_anchor=(0.5, -0.13))
ax[0].set_title('A  Pre-peak coverage by horizon', loc='left', fontsize=10.5, color=NAVY)
ax[1].plot(x, HOR['pabove'] * 100, marker='o', color=RUST, lw=1.6, ms=5)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'h={int(h)}' for h in HOR.horizon])
ax[1].set_ylabel('% of observations above upper bound', fontsize=9)
ax[1].set_ylim(0, 62)
ax[1].set_title('B  The one-sided miss survives at every horizon', loc='left',
                fontsize=10.5, color=NAVY)
for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.tight_layout(); save(fig, 'fig5-horizon')


# ---------------- Figure 6: coverage by growth ----------------
t = truth.sort_values(['location', 'date'])
t['g'] = np.log((t.value + 1) / (t.groupby('location').value.shift(1) + 1))
e2 = e.merge(t[['date', 'location', 'g']], left_on=['target_end_date', 'location'],
             right_on=['date', 'location'], how='left')
e2['gbin'] = pd.cut(e2.g, [-9, -0.15, -0.05, 0.05, 0.15, 9],
                    labels=['Falling', 'Slow fall', 'Flat', 'Slow rise', 'Steep rise'])
tmp = (e2.assign(above=(e2.y > e2.q975).astype(float))
       .groupby('gbin', observed=True)
       .agg(n=('y', 'size'), cov=('orig_cov95', 'mean'), above=('above', 'mean')))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.bar(tmp.index.astype(str), tmp['cov'], color=[GREEN, GREEN, GREY, GOLD, RUST], width=.62)
ax.axhline(.95, color='#0F172A', ls='--', lw=1)
ax.text(4.42, .966, 'nominal 95%', fontsize=8, color='#0F172A', ha='right')
for i, (idx, r) in enumerate(tmp.iterrows()):
    # Put value cleanly inside top of bar (white bold) so dashed line never crosses text
    ax.text(i, r['cov'] - .065, f"{r['cov']:.3f}", ha='center', fontsize=8.4,
            color='white', fontweight='bold')
    ax.text(i, .045, f'n={int(r.n):,}', ha='center', fontsize=7.8, color='white')
ax.set_ylim(0, 1.06); ax.set_ylabel('Empirical coverage of the 95% interval')
ax.set_xlabel('Log growth rate in the target week')
_f = e2[e2.gbin == 'Steep rise']; _x = _f[_f.ph4 != 'turn_peak']
ax.text(.02, -.19, f'Steep-rise group excluding pre-peak rows: {_x.orig_cov95.mean():.3f} '
        f'(n={len(_x):,})', transform=ax.transAxes, fontsize=8, color=GREY)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#E2E8F0', lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig6-growth')


# ---------------- Figure 7: across models ----------------
p = PER
fig, ax = plt.subplots(figsize=(6.8, 4.6))
ax.scatter(100 * p.dCOV_ls, p.dWIS_ls, s=np.clip(p.n / 6, 12, 110), color=NAVY,
           alpha=.45, edgecolor='white', lw=.7, label='Log-location shift')
ax.scatter(100 * p.dCOV_add, p.dWIS_add, s=np.clip(p.n / 6, 12, 110), color=GOLD,
           alpha=.45, edgecolor='white', lw=.7, label='Fixed-width shift')
ax.axhline(0, color='#0F172A', lw=1); ax.axvline(0, color='#0F172A', lw=1)
ax.set_xlabel('Δ coverage (percentage points)'); ax.set_ylabel('Δ WIS (%)')
ax.set_xlim(-8, 58); ax.set_ylim(-60, 118)
ax.text(.98, .97, f'Log-location: WIS improves {int((p.dWIS_ls<0).sum())}/{len(p)}, '
        f'coverage improves {int((p.dCOV_ls>0).sum())}/{len(p)}',
        transform=ax.transAxes, fontsize=8.3, color=NAVY, va='top', ha='right',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
ax.text(.98, .90, f'Fixed-width: WIS improves {int((p.dWIS_add<0).sum())}/{len(p)}, '
        f'coverage improves {int((p.dCOV_add>0).sum())}/{len(p)}',
        transform=ax.transAxes, fontsize=8.3, color=GOLD, va='top', ha='right',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
top = p.sort_values('dWIS_ls', ascending=False).head(2).reset_index(drop=True)
for k, r in top.iterrows():
    if k == 0:
        # Place NAU-epymorph label below-right of the point in open space, away from top-right text
        ax.annotate(f"{r.model} ({r.dWIS_ls:+.1f}%)", (100 * r.dCOV_ls, r.dWIS_ls),
                    xytext=(2.5, 86), fontsize=7.8, color=NAVY,
                    arrowprops=dict(arrowstyle='->', color=NAVY, lw=0.8))
    else:
        ax.annotate(f"{r.model} ({r.dWIS_ls:+.1f}%)", (100 * r.dCOV_ls, r.dWIS_ls),
                    textcoords='offset points', xytext=(8, 4), fontsize=7.8, color=NAVY)
ax.legend(frameon=False, fontsize=8.5, loc='lower right')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(color='#E2E8F0', lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig7-models')


# ---------------- Figure 8: Leading-ED asymmetric upper-tail recalibration ----------------
fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw={'width_ratios': [1.0, 1.35]})
# Panel A: Pre-peak vs post-peak ROC-AUC (lag-1 hospital vs lag-1 ED growth)
seasons_lbl = ['2023–24', '2024–25', '2025–26']
s_keys = ['2023', '2024', '2025']
x = np.arange(3); w = 0.34
auc_g0 = [ED['auc_comparison'][k]['g0_pk_vs_post'] for k in s_keys]
auc_ed = [ED['auc_comparison'][k]['ged0_pk_vs_post'] for k in s_keys]
b1 = ax[0].bar(x - w / 2, auc_g0, w, color=GREY, label='Hospital lag-1 growth ($g_0$)')
b2 = ax[0].bar(x + w / 2, auc_ed, w, color=NAVY, label='NSSP ED lag-1 growth ($g_{\\mathrm{ED},0}$)')
for bars, c in [(b1, GREY), (b2, NAVY)]:
    for bar in bars:
        h = bar.get_height()
        ax[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f'{h:.3f}',
                   ha='center', va='bottom', fontsize=8.0, color=c, fontweight='bold')
ax[0].axhline(0.5, color='#94A3B8', ls='--', lw=0.9)
ax[0].set_xticks(x); ax[0].set_xticklabels(seasons_lbl, fontsize=9)
ax[0].set_ylim(0.45, 0.86)
ax[0].set_ylabel('ROC-AUC (pre-peak vs. post-peak)', fontsize=9.5)
ax[0].legend(frameon=False, fontsize=8.2, loc='upper left')
ax[0].set_title('A  Pre-peak vs. post-peak discrimination', loc='left', fontsize=10.5, color=NAVY)
ax[0].spines['top'].set_visible(False); ax[0].spines['right'].set_visible(False)
ax[0].grid(axis='y', color='#E2E8F0', lw=0.7); ax[0].set_axisbelow(True)

# Panel B: All-phase paired delta WIS (95% cluster-bootstrap CI)
rows_b = [
    ('Lag-1 hosp gate (θ=0.20, sym.)', ED['arms']['hosp_gate_sym_020']['all_delta'], ED['arms']['hosp_gate_sym_020']['all_delta_ci'], RUST),
    ('Unconditional upper-tail', ED['arms']['uncond_upper']['all_delta'], ED['arms']['uncond_upper']['all_delta_ci'], GOLD),
    ('Lag-1 hosp accel + upper-tail', ED['arms']['hosp_accel_upper']['all_delta'], ED['arms']['hosp_accel_upper']['all_delta_ci'], GREY),
    ('Leading-ED LOSO + upper-tail', ED['arms']['ed_loso_upper']['all_delta'], ED['arms']['ed_loso_upper']['all_delta_ci'], GREEN),
    ('Leading-ED pos + upper-tail', ED['arms']['ed_pos_upper']['all_delta'], ED['arms']['ed_pos_upper']['all_delta_ci'], GREEN),
    ('Leading-ED accel + upper-tail (Pooled)', ED['arms']['ed_accel_upper']['all_delta'], ED['arms']['ed_accel_upper']['all_delta_ci'], NAVY),
    ('  2023–24 (ED accel + upper-tail)', ED['arms']['ed_accel_upper']['seasons']['2023']['delta_wis'], ED['arms']['ed_accel_upper']['seasons']['2023']['delta_ci'], NAVY),
    ('  2024–25 (ED accel + upper-tail)', ED['arms']['ed_accel_upper']['seasons']['2024']['delta_wis'], ED['arms']['ed_accel_upper']['seasons']['2024']['delta_ci'], NAVY),
    ('  2025–26 (ED accel + upper-tail)', ED['arms']['ed_accel_upper']['seasons']['2025']['delta_wis'], ED['arms']['ed_accel_upper']['seasons']['2025']['delta_ci'], NAVY),
]
rows_b = rows_b[::-1]
yb = np.arange(len(rows_b))
for i, (lab, est, ci, c) in enumerate(rows_b):
    ax[1].plot([ci[0], ci[1]], [i, i], color=c, lw=2.0)
    ax[1].scatter([est], [i], color=c, s=46 if 'Pooled' not in lab else 64, zorder=4)
    txt_x = ci[1] + 0.45 if est >= 0 else ci[0] - 0.45
    ha = 'left' if est >= 0 else 'right'
    ax[1].text(txt_x, i, f'{est:+.2f}', va='center', ha=ha, fontsize=8.3, color=c,
               fontweight='bold' if 'Pooled' in lab else 'normal')
ax[1].axhline(2.5, color='#CBD5E1', ls=':', lw=1.0)
ax[1].axvline(0, color='#0F172A', lw=1.1)
ax[1].set_yticks(yb); ax[1].set_yticklabels([r[0] for r in rows_b], fontsize=8.8)
ax[1].set_xlim(-12.5, 19.2)
ax[1].set_xlabel('All-phase paired ΔWIS (count scale; negative = improvement)', fontsize=9.2)
ax[1].set_title('B  All-phase ΔWIS across ablations & seasons', loc='left', fontsize=10.5, color=NAVY)
ax[1].spines['top'].set_visible(False); ax[1].spines['right'].set_visible(False)
ax[1].grid(axis='x', color='#E2E8F0', lw=0.7); ax[1].set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig8-leading-ed')

print('figures written to', OUT)
print('growth n', tmp['n'].tolist(), 'excl', len(_x))
