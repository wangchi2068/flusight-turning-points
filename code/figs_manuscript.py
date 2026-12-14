"""Manuscript figures 1-7, English labels, regenerated from saved outputs.

Every panel is drawn from files already produced by the chain:
  out/recal.pkl, out/rev.pkl, out/rev_summary.json, out/rev3_boot.json,
  out/rev2_lambda.csv, out/rev2_horizon.csv, out/rev_per_model.csv,
  out/causal_aci_tables.json, hub/target-data/target-hospital-admissions.csv.

The online-scale arm is the causal one (scalar gamma=0.05), so Figures 2 and 4
match the corrected tables rather than the legacy aci2 path.

Usage:  python3 code/figs_manuscript.py [outdir]     (default /workspace/out/en)
"""
import sys, json
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = sys.argv[1] if len(sys.argv) > 1 else '/workspace/out/en'
import os
os.makedirs(OUT, exist_ok=True)

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'
NAVY = '#1E3A5F'; RUST = '#C85A32'; GREEN = '#2E6F5E'; GREY = '#64748B'; GOLD = '#B08968'

rec = pd.read_pickle('/workspace/study/out/recal.pkl')
rev = pd.read_pickle('/workspace/study/out/rev.pkl')
R = json.load(open('/workspace/study/out/rev_summary.json'))
B3 = json.load(open('/workspace/study/out/rev3_boot.json'))
CA = json.load(open('/workspace/study/out/causal_aci_tables.json'))
LAM = pd.read_csv('/workspace/study/out/rev2_lambda.csv')
HOR = pd.read_csv('/workspace/study/out/rev2_horizon.csv')
PER = pd.read_csv('/workspace/study/out/rev_per_model.csv')
truth = pd.read_csv('/workspace/study/hub/target-data/target-hospital-admissions.csv',
                    parse_dates=['date'])
truth['location'] = truth.location.astype(str)
ev = pd.read_csv('/workspace/study/out/events.csv', parse_dates=['event_date'])

e = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)]
er = rec[(rec.model == 'FluSight-ensemble') & (rec.location != 'US') & (rec.season < 2026)]
PH = ['turn_peak', 'post_peak', 'turn_trough', 'stable']
PL = ['Pre-peak', 'Post-peak', 'Trough', 'Stable']


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)


# ---------------- Figure 1: anatomy of the failure ----------------
us = truth[truth.location == 'US'].sort_values('date')
us = us[us.date >= '2023-08-01']
fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={'width_ratios': [1.55, 1]})
ax[0].plot(us.date, us.value, color=NAVY, lw=1.6)
ue = ev[(ev.location == 'US') & (ev.season >= 2023)]
for _, r in ue.iterrows():
    ax[0].scatter(r.event_date, r.level, marker='v' if r.type == 'peak' else '^', s=46,
                  color=RUST if r.type == 'peak' else GREEN, zorder=5,
                  edgecolor='white', linewidth=.8)
ax[0].set_title('A  US national weekly admissions, detected peaks and troughs',
                loc='left', fontsize=11, color=NAVY)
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
              label=lab, width=.6)
    bot += comp[:, j]
for i, v in enumerate(comp):
    ax[1].text(i, 1.02, f'n={len(subs[i])}', ha='center', fontsize=8.5, color=GREY)
ax[1].set_ylim(0, 1.10); ax[1].set_ylabel('Share of WIS')
ax[1].set_title('B  Where the score loss comes from', loc='left', fontsize=11, color=NAVY)
ax[1].legend(frameon=False, fontsize=7.5, loc='upper center',
             bbox_to_anchor=(0.5, -0.12), ncol=2)
for s in ['top', 'right']:
    ax[1].spines[s].set_visible(False)
fig.suptitle(f'Failure at turns is one-sided: {comp[0,1]*100:.1f}% of WIS comes from underprediction',
             fontsize=12.5, x=0.01, ha='left', y=1.0)
fig.tight_layout(rect=[0, 0, 1, .95]); save(fig, 'fig1-failure')

# ---------------- Figure 2: calibration by phase ----------------
aci_cov = {p: CA['scalar_0.05'][p]['cov'] for p in PH}
fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={'width_ratios': [1.35, 1]})
V = [('orig', 'Original', GREY), ('addshift', 'Equal-width shift', GOLD),
     ('logshift', 'Log-location shift', NAVY)]
x = np.arange(4); w = .2
for k, (v, lab, c) in enumerate(V):
    vals = [e[e.ph4 == p][f'{v}_cov95'].mean() for p in PH]
    ax[0].bar(x + (k - 1.5) * w, vals, w, color=c, label=lab)
ax[0].bar(x + 1.5 * w, [aci_cov[p] for p in PH], w, color=GREEN,
          label='Online scale (causal ACI)')
ax[0].axhline(.95, color='#0F172A', ls='--', lw=1)
ax[0].text(0.02, .962, 'nominal 95%', fontsize=8, color='#0F172A')
ax[0].set_xticks(x); ax[0].set_xticklabels(PL); ax[0].set_ylim(0, 1.04)
ax[0].set_ylabel('Empirical coverage of the 95% interval')
ax[0].legend(frameon=False, fontsize=8, ncol=4, loc='upper center',
             bbox_to_anchor=(0.5, -0.13))
ax[0].set_title('A  Coverage by phase, four treatments (non-US)', loc='left',
                fontsize=11, color=NAVY)
for s in ['top', 'right']:
    ax[0].spines[s].set_visible(False)

rows = []
for p, plab in [('turn_peak', 'Pre-peak'), ('post_peak', 'Post-peak')]:
    for v, lab, c in [('addshift', 'Equal-width shift', GOLD),
                      ('logshift', 'Log-location', NAVY),
                      ('aci', 'Causal ACI', GREEN)]:
        if v == 'aci':
            key = 'scalar_0.05_' + p
            est = CA['boot_' + key]['point_dw']
            ci = CA['boot_' + key]['dw']
        else:
            est, ci = R[p][v + '_dWIS']
        base = e[e.ph4 == p].orig_wis.mean()
        rows.append((f'{plab} · {lab}', 100 * est / base, 100 * ci[0] / base,
                     100 * ci[1] / base, c))
rows = rows[::-1]; y = np.arange(len(rows))
for i, (lab, v, lo, hi, c) in enumerate(rows):
    ax[1].plot([lo, hi], [i, i], color=c, lw=1.6)
    ax[1].scatter([v], [i], color=c, s=40, zorder=4)
ax[1].axvline(0, color='#0F172A', lw=1)
ax[1].set_yticks(y); ax[1].set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax[1].set_xlabel('WIS change relative to the original forecast (%)')
ax[1].set_title('B  Paired differences and cluster-bootstrap intervals', loc='left',
                fontsize=11, color=NAVY)
for s in ['top', 'right']:
    ax[1].spines[s].set_visible(False)
ax[1].grid(axis='x', color='#E2E8F0', lw=.7); ax[1].set_axisbelow(True)
fig.suptitle('Location before the peak, adaptation after: where each correction fails',
             fontsize=12.5, x=0.01, ha='left', y=1.0)
fig.tight_layout(rect=[0, 0, 1, .95]); save(fig, 'fig2-calibration')

# ---------------- Figure 3: log-WIS decomposition ----------------
def _c(v):
    r = LAM[(LAM.phase == 'turn_peak') & (LAM.variant == v)].iloc[0]
    return [r['med'], r['width'], r['below'], r['above']]
comp = {'orig': _c('orig'), 'logshift': _c('logshift')}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 1.1]})
labels = ['Median', 'Width', 'Below bound', 'Above bound']; cols = [GREY, GREEN, GOLD, RUST]
x = np.arange(2); bot = np.zeros(2)
for i, (lab, c) in enumerate(zip(labels, cols)):
    v = np.array([comp['orig'][i], comp['logshift'][i]])
    ax[0].bar(x, v, bottom=bot, color=c, width=.55, label=lab, edgecolor='white', lw=.6)
    for j in range(2):
        if v[j] > .05:
            ax[0].text(x[j], bot[j] + v[j] / 2, f'{v[j]:.3f}', ha='center',
                       va='center', fontsize=8, color='white')
    bot += v
for j in range(2):
    ax[0].text(x[j], bot[j] + .012, f'{bot[j]:.3f}', ha='center', fontsize=9,
               color=NAVY, fontweight='bold')
ax[0].set_xticks(x); ax[0].set_xticklabels(['Original', 'Log-location'], fontsize=9.5)
ax[0].set_ylabel('Log WIS component', fontsize=9.5); ax[0].set_ylim(0, .62)
ax[0].legend(frameon=False, fontsize=8.2, ncol=2, loc='upper right')
w_o = comp['orig'][1]; w_s = comp['logshift'][1]
ax[0].annotate(f'Width term {w_o:.4f} → {w_s:.4f}\n(relative width unchanged)',
               xy=(0.5, .115), xytext=(0.42, .235), ha='right', fontsize=8.2,
               color=GREEN, arrowprops=dict(arrowstyle='->', color=GREEN, lw=.9))
ax[0].set_title('A  On the log scale the fall comes from the above-bound penalty',
                loc='left', fontsize=10.5, color=NAVY)
for ph, lab, c, mk in [('turn_peak', 'Pre-peak', RUST, 'o'),
                       ('post_peak', 'Post-peak', GREY, 's')]:
    s = LAM[(LAM.phase == ph) & LAM.lam.notna()].sort_values('lam')
    ax[1].plot(s['cov'], s['lwis'], marker=mk, color=c, lw=1.6, ms=5, label=lab)
    for _, r in s.iterrows():
        if r.lam in (1.0, 1.4):
            ax[1].annotate(f'λ={r.lam:g}', (r['cov'], r['lwis']),
                           textcoords='offset points',
                           xytext=(4, -11) if ph == 'turn_peak' else (4, 7),
                           fontsize=8, color=c)
ax[1].set_xlabel('95% coverage', fontsize=9.5); ax[1].set_ylabel('Log WIS', fontsize=9.5)
ax[1].legend(frameon=False, fontsize=8.5, loc='upper left')
ax[1].set_title('B  Changing relative width λ around a fixed centre', loc='left',
                fontsize=10.5, color=NAVY)
for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.suptitle('The centre does most of the work; width covers the rest', fontsize=12.5,
             x=.01, ha='left', y=1.02)
fig.tight_layout(); save(fig, 'fig3-decomposition')

# ---------------- Figure 4: frontier and alternatives ----------------
fr = R['frontier']; fig, ax = plt.subplots(figsize=(6.6, 4.5))
for lab, c, mk in [('turn_peak', NAVY, 'o'), ('stable', GREEN, 's')]:
    a = np.array(fr[lab])
    ax.plot(a[:, 2], a[:, 1], color=c, lw=1.8, marker=mk, ms=3.5,
            label='Pre-peak' if lab == 'turn_peak' else 'Stable')
    i = np.argmin(np.abs(a[:, 0] - 1.0))
    ax.scatter(a[i, 2], a[i, 1], s=90, facecolor='white', edgecolor=c, lw=1.8, zorder=5)
    ax.annotate('λ=1', (a[i, 2], a[i, 1]), textcoords='offset points',
                xytext=(-32, -16) if lab == 'turn_peak' else (-30, 10), fontsize=8.5, color=c)
    j = np.argmin(np.abs(a[:, 2] - 0.95))
    ax.scatter(a[j, 2], a[j, 1], marker='*', s=140, color=GOLD, zorder=6)
    ax.annotate(f'λ={a[j,0]:.2f}', (a[j, 2], a[j, 1]), textcoords='offset points',
                xytext=(12, 2) if lab == 'turn_peak' else (10, -14), fontsize=8, color=GOLD)
tp = R['turn_peak']
ax.scatter(tp['orig']['cov95'], tp['orig']['wis'], s=60, color=RUST, zorder=5)
ax.annotate('Original', (tp['orig']['cov95'], tp['orig']['wis']),
            textcoords='offset points', xytext=(6, -13), fontsize=8.5, color=RUST)
ax.scatter(CA['scalar_0.05']['turn_peak']['cov'], CA['scalar_0.05']['turn_peak']['wis'],
           s=80, marker='D', color=GREEN, zorder=5)
ax.annotate('Causal ACI', (CA['scalar_0.05']['turn_peak']['cov'],
                           CA['scalar_0.05']['turn_peak']['wis']),
            textcoords='offset points', xytext=(8, 4), fontsize=8.5, color=GREEN)
ax.scatter(tp['addshift']['cov95'], tp['addshift']['wis'], s=80, marker='P',
           color=GOLD, zorder=5)
ax.annotate('Equal-width shift', (tp['addshift']['cov95'], tp['addshift']['wis']),
            textcoords='offset points', xytext=(8, -12), fontsize=8.5, color=GOLD)
ax.axvline(.95, color='#0F172A', ls='--', lw=.9)
ax.text(.952, ax.get_ylim()[1] * .98, '0.95', fontsize=8, va='top')
ax.text(.02, .03, 'Curves: log-location shift with width factor λ', transform=ax.transAxes,
        fontsize=7.5, color=GREY)
ax.set_xlabel('Empirical coverage of the 95% interval')
ax.set_ylabel('Mean WIS (non-US)')
ax.set_title('The frontier and where the alternatives sit', loc='left', fontsize=11, color=NAVY)
ax.legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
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
ax[0].text(.02, .958, 'nominal 95%', fontsize=7.5, color=RUST,
           transform=ax[0].get_yaxis_transform())
ax[0].set_xticks(x); ax[0].set_xticklabels([f'h={int(h)}' for h in HOR.horizon])
ax[0].set_ylim(0, 1.02); ax[0].set_ylabel('95% coverage', fontsize=9)
ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc='upper center',
             bbox_to_anchor=(0.5, -0.13))
ax[0].set_title('A  Pre-peak coverage by horizon', loc='left', fontsize=10.5, color=NAVY)
ax[1].plot(x, HOR['pabove'] * 100, marker='o', color=RUST, lw=1.6, ms=5)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'h={int(h)}' for h in HOR.horizon])
ax[1].set_ylabel('% of observations above upper bound', fontsize=9)
ax[1].set_ylim(0, 60)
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
ax.text(4.45, .962, 'nominal 95%', fontsize=8, color='#0F172A', ha='right')
for i, (idx, r) in enumerate(tmp.iterrows()):
    ax.text(i, r['cov'] + .015, f"{r['cov']:.2f}", ha='center', fontsize=9, color='#0F172A')
    ax.text(i, .05, f'n={int(r.n)}', ha='center', fontsize=8, color='white')
ax.set_ylim(0, 1.05); ax.set_ylabel('Empirical coverage of the 95% interval')
ax.set_xlabel('Log growth rate in the target week')
ax.set_title('Coverage falls with growth: the accelerating phase is the main gap',
             loc='left', fontsize=11, color=NAVY)
_f = e2[e2.gbin == 'Steep rise']; _x = _f[_f.ph4 != 'turn_peak']
ax.text(.02, -.20, f'Steep-rise group excluding pre-peak rows: {_x.orig_cov95.mean():.3f} '
        f'(n={len(_x):,})', transform=ax.transAxes, fontsize=8, color=GREY)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#E2E8F0', lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig6-growth')

# ---------------- Figure 7: across models ----------------
p = PER
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.scatter(100 * p.dCOV_ls, p.dWIS_ls, s=np.clip(p.n / 6, 12, 110), color=NAVY,
           alpha=.45, edgecolor='white', lw=.7, label='Log-location shift')
ax.scatter(100 * p.dCOV_add, p.dWIS_add, s=np.clip(p.n / 6, 12, 110), color=GOLD,
           alpha=.45, edgecolor='white', lw=.7, label='Equal-width shift')
ax.axhline(0, color='#0F172A', lw=1); ax.axvline(0, color='#0F172A', lw=1)
ax.set_xlabel('Δ coverage (percentage points)'); ax.set_ylabel('Δ WIS (%)')
ax.set_ylim(-60, 118)
ax.set_title(f'{len(p)} models: WIS and coverage change for two corrections',
             loc='left', fontsize=11, color=NAVY)
ax.text(.98, .97, f'Log-location: WIS improves {int((p.dWIS_ls<0).sum())}/{len(p)}, '
        f'coverage improves {int((p.dCOV_ls>0).sum())}/{len(p)}',
        transform=ax.transAxes, fontsize=8.5, color=NAVY, va='top', ha='right')
ax.text(.98, .91, f'Equal-width: WIS improves {int((p.dWIS_add<0).sum())}/{len(p)}, '
        f'coverage improves {int((p.dCOV_add>0).sum())}/{len(p)}',
        transform=ax.transAxes, fontsize=8.5, color=GOLD, va='top', ha='right')
top = p.sort_values('dWIS_ls', ascending=False).head(2).reset_index(drop=True)
for k, r in top.iterrows():
    off = (0, 10) if k == 0 else (10, 4)
    ax.annotate(f"{r.model} ({r.dWIS_ls:+.1f}%)", (100 * r.dCOV_ls, r.dWIS_ls),
                textcoords='offset points', xytext=off, fontsize=7.5, color=NAVY)
ax.legend(frameon=False, fontsize=8.5, loc='lower right')
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.grid(color='#E2E8F0', lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, 'fig7-models')

print('figures written to', OUT)
print('growth n', tmp['n'].tolist(), 'excl', len(_x))
