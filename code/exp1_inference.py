"""Experiment 1 (M2): dependence-robust inference for every correction stage and every ablation arm.

Replaces the season x jurisdiction cluster bootstrap by
  * 'week'      : season x reference-week clusters (weeks resampled within season, all jurisdictions together),
  * 'week_flat' : the same clusters pooled over seasons (the reviewer's check),
  * 'mbb2/4/8'  : moving-block bootstrap over weeks within season, block length 2 / 4 / 8,
and keeps the authors' scheme ('legacy', season x jurisdiction clusters, B = 5000) only for comparison.
B = 5000 draws, seed 20261214, common random numbers across arms (paired).

Outputs (results/revision/):
  exp1_arm_stats.csv        long table: arm x scope x metric x scheme -> estimate, 95% CI, p(draw >= 0)
  exp1_skill_cells.csv      per-jurisdiction-season skill (median / mean / share improved) with intervals
  exp1_season_share.csv     share of the pooled gain contributed by each season (+ equal-season-weight mean)
  exp1_loo.csv              leave-one-season-out, leave-top-states-out, leave-one-state-out range
  exp1_table12.csv          the authors' Table 12 regenerated with dependence-robust intervals
  exp1_rowscores_ensemble.parquet  row-level WIS / log WIS / coverage of every arm (for later steps)
  exp1_summary.json         checks against the authors' saved numbers and headline results
"""
import time

from revlib import *  # noqa: F401,F403
import causal_aci

t00 = time.time()
e = ensemble_panel()
n = len(e)
Q0 = e[QC].to_numpy(float)
y = e.y.to_numpy(float)
season = e.season.to_numpy()
ph = e.ph4.to_numpy()
pop = e.pop100k.to_numpy(float)

# ------------------------------------------------------------------------------ stage parameters from rev.pkl
rev = pd.read_pickle(P('out/rev.pkl'))
rev = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)]
rev = rev[['reference_date', 'location', 'horizon', 'b56', 's56', 'd56', 'bh', 'b28', 'b14', 'saci',
           'logshift_wis', 'addshift_wis', 'logscale_wis', 'logboth_wis', 'aci_wis', 'logshift14_wis',
           'logshift28_wis', 'logshift_h_wis']].rename(columns={'b56': 'b56_rev'})
e = e.merge(rev, on=['reference_date', 'location', 'horizon'], how='left', validate='1:1')
assert e[['s56', 'd56', 'bh', 'b28', 'b14', 'saci']].notna().all().all()
assert np.abs(e.b56 - e.b56_rev).max() == 0
m0 = np.log1p(Q0[:, 11])
pos = Q0[:, 11] > 0
bb = {k: e[k].to_numpy(float) for k in ('b56', 'bh', 'b28', 'b14')}
s56 = e.s56.to_numpy(float)

arms = {}      # name -> (Q matrix, trigger mask or None, family)
arms['original'] = (Q0, np.zeros(n, bool), 'original')
# stage 1-2: location corrections
arms['addshift56'] = (np.clip(Q0 + e.d56.to_numpy(float)[:, None], 0, None), None, 'location')
arms['logshift56'] = (log_shift(Q0, bb['b56'], W_FULL), None, 'location')
arms['logshift14'] = (log_shift(Q0, bb['b14'], W_FULL), None, 'location')
arms['logshift28'] = (log_shift(Q0, bb['b28'], W_FULL), None, 'location')
arms['logshift_h'] = (log_shift(Q0, bb['bh'], W_FULL), None, 'location')
# stage 3: width controls
sc = lambda s_: np.where(pos[:, None], np.expm1(m0[:, None] + s_[:, None] * (np.log1p(Q0) - m0[:, None])), Q0)
arms['logscale'] = (sc(s56), None, 'width')
arms['logboth'] = (np.where(pos[:, None], np.expm1(m0[:, None] + bb['b56'][:, None] + s56[:, None] * (np.log1p(Q0) - m0[:, None])),
                            log_shift(Q0, bb['b56'], W_FULL)), None, 'width')
arms['aci_style_shared_h0'] = (sc(e.saci.to_numpy(float)), None, 'online')
# stage 4: causal online adaptation (authors' causal_aci.py on the identical timeline)
er = e.copy()
er['median'] = Q0[:, 11]
er = er.sort_values(['reference_date', 'location', 'horizon']).reset_index(drop=True)
keys_sorted = er[['reference_date', 'location', 'horizon']]
for mode in ['scalar', 'two', 'quant', 'add_quant']:
    for g in [0.05, 0.15, 0.30]:
        Qa = causal_aci.run(er, mode, g)
        d = keys_sorted.copy()
        for j, c in enumerate(QC):
            d[c] = Qa[:, j]
        d = e[['reference_date', 'location', 'horizon']].merge(d, on=['reference_date', 'location', 'horizon'], how='left')
        assert d[QC].notna().all().all()
        arms[f'online_{mode}_g{g}'] = (d[QC].to_numpy(float), None, 'online')
        print('online', mode, g, round(time.time() - t00), 's', flush=True)
# stage 5: lag-1 hospital growth gates at theta = 0.20 (gate.py)
g0 = e.g0.to_numpy(float)
g1 = e.g1.to_numpy(float)
b56 = bb['b56']
Qls = log_shift(Q0, b56, W_FULL)
for nm, on in [('gate_hard1wk_020', np.isfinite(g0) & (g0 > .20)),
               ('gate_smooth2wk_020', np.isfinite(g0) & np.isfinite(g1) & ((g0 + g1) / 2 > .20)),
               ('gate_nondecel_020', np.isfinite(g0) & np.isfinite(g1) & (g0 > .20) & (g0 >= g1))]:
    arms[nm] = (np.where(on[:, None], Qls, Q0), on, 'hosp_gate')
w_soft = np.where(np.isfinite(g0), np.clip(g0 / .20, 0, 1), 0.0)
arms['gate_soft_020'] = (np.expm1(np.log1p(Q0) + (w_soft * b56)[:, None]), w_soft > 0, 'hosp_gate')
# stage 6: Table 12 arms
for nm, spec in TABLE12.items():
    Qt, on = apply_spec(e, Q0, **spec)
    arms[nm] = (Qt, on, 'table12')
# ED-LOSO threshold arm (authors' 1-parameter LOSO scan)
ged0 = e.ged0.to_numpy(float)
w_orig_row = score_rows(Q0, y)['wis']
grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
loso_on = np.zeros(n, bool)
loso_folds = {}
for sh in SEASONS:
    tr, te = season != sh, season == sh
    best, bt = 1e9, None
    for tau in grid:
        on = np.isfinite(ged0) & (ged0 > tau) & (b56 > 0)
        w = score_rows(np.where(on[:, None], log_shift(Q0, b56, W_UP), Q0), y)['wis']
        if w[tr].mean() < best:
            best, bt = w[tr].mean(), tau
    on = np.isfinite(ged0) & (ged0 > bt) & (b56 > 0)
    loso_on[te] = on[te]
    loso_folds[str(sh)] = {'tau_star': bt, 'trigger_rate': float(on[te].mean())}
arms['ed_loso_upper'] = (np.where(loso_on[:, None], log_shift(Q0, b56, W_UP), Q0), loso_on, 'table12')

# ------------------------------------------------------------------------------ row scores
rows = {}
for nm, (Q, on, fam) in arms.items():
    rows[nm] = score_rows(Q, y)
trig = {nm: (None if arms[nm][1] is None else float(arms[nm][1].mean())) for nm in arms}
# consistency with the authors' saved stage columns
chk = {}
for nm, col in [('logshift56', 'logshift_wis'), ('addshift56', 'addshift_wis'), ('logscale', 'logscale_wis'),
                ('logboth', 'logboth_wis'), ('aci_style_shared_h0', 'aci_wis'), ('logshift14', 'logshift14_wis'),
                ('logshift28', 'logshift28_wis'), ('logshift_h', 'logshift_h_wis')]:
    chk[nm] = float(np.abs(rows[nm]['wis'] - e[col].to_numpy(float)).max())
print('max |recomputed WIS - rev.pkl stage WIS|:', chk, flush=True)

# ------------------------------------------------------------------------------ inference
boot = Boot(e)
SCHEMES = ['week', 'week_flat', 'mbb2', 'mbb4', 'mbb8']
scopes = {'all': np.ones(n, bool)}
for s in SEASONS:
    scopes[SEASON_LABEL[s]] = season == s
for p in PHASES:
    scopes['phase:' + p] = ph == p
cells = pd.Categorical(e.location.astype(str) + '|' + e.season.astype(str)).codes.astype(np.int64)
ncell = cells.max() + 1

base = rows['original']
stat_rows = []
skill_rows = []
share_rows = []
for nm in arms:
    if nm == 'original':
        continue
    r = rows[nm]
    dw = r['wis'] - base['wis']
    dl = r['lwis'] - base['lwis']
    dp = dw / pop
    dc = r['cov'] - base['cov']
    for sc_name, msk in scopes.items():
        metrics = {
            'd_wis': (dw, None), 'd_wis_per100k': (dp, None), 'd_logwis': (dl, None), 'd_cov95': (dc, None),
            'rel_wis': (r['wis'], base['wis']), 'rel_wis_per100k': (r['wis'] / pop, base['wis'] / pop),
            'rel_logwis': (r['lwis'], base['lwis']),
        }
        for met, (num, den) in metrics.items():
            for sch in SCHEMES:
                if den is None:
                    res = boot.ratio(sch, num, mask=msk)
                else:        # relative change: sum(new)/sum(old) - 1
                    d = boot.draws_ratio(sch, num, den, mask=msk) - 1
                    pt = num[msk].sum() / den[msk].sum() - 1
                    res = {'est': float(pt), 'lo': float(np.quantile(d, .025)), 'hi': float(np.quantile(d, .975)),
                           'se': float(d.std(ddof=1)), 'p_ge0': float((d >= 0).mean()), 'n_draws': int(len(d))}
                if met.startswith('rel'):
                    for k in ('est', 'lo', 'hi', 'se'):
                        res[k] *= 100.0
                stat_rows.append(dict(arm=nm, scope=sc_name, n=int(msk.sum()), metric=met, scheme=sch, **res))
        # legacy (authors') cluster bootstrap on the count-scale WIS delta for the same scope
        res = boot.legacy(dw, msk)
        stat_rows.append(dict(arm=nm, scope=sc_name, n=int(msk.sum()), metric='d_wis', scheme='legacy', **res,
                              se=np.nan, p_ge0=np.nan, n_draws=B_DRAWS))
    # per-jurisdiction-season skill
    for sc_name in ['all'] + [SEASON_LABEL[s] for s in SEASONS]:
        msk = scopes[sc_name]
        for sch in ['week', 'mbb4']:
            sk = cell_skill_stats(boot, sch, r['wis'], base['wis'], cells, ncell, mask=msk)
            skill_rows.append(dict(arm=nm, scope=sc_name, scheme=sch, **sk))
    # share of the pooled gain from each season (ratio of season sum to total sum of paired differences)
    for sch in ['week', 'mbb4']:
        tot = dw.sum()
        for s in SEASONS:
            msk = season == s
            res = boot.ratio(sch, dw * msk, dw)
            res['est'] = float(dw[msk].sum() / tot)
            share_rows.append(dict(arm=nm, season=SEASON_LABEL[s], scheme=sch, kind='share_of_total_delta', **res))
        # equal-season-weight mean of the three per-season mean deltas
        ds = np.stack([boot.draws_ratio(sch, dw, mask=(season == s)) for s in SEASONS])
        dm = ds.mean(0)
        pt = float(np.mean([dw[season == s].mean() for s in SEASONS]))
        share_rows.append(dict(arm=nm, season='equal_weight_mean', scheme=sch, kind='mean_of_season_means', est=pt,
                               lo=float(np.quantile(dm, .025)), hi=float(np.quantile(dm, .975)),
                               se=float(dm.std(ddof=1)), p_ge0=float((dm >= 0).mean()), n_draws=int(len(dm))))
    print('arm done', nm, round(time.time() - t00), 's', flush=True)

stats = pd.DataFrame(stat_rows)
stats.to_csv(RES / 'exp1_arm_stats.csv', index=False)
pd.DataFrame(skill_rows).to_csv(RES / 'exp1_skill_cells.csv', index=False)
pd.DataFrame(share_rows).to_csv(RES / 'exp1_season_share.csv', index=False)
print('saved stats/skill/share', round(time.time() - t00), 's', flush=True)

# ------------------------------------------------------------------------------ leave-out checks
loo_rows = []
loc = e.location.astype(str).to_numpy()
pm = pop_map()
top_pop = sorted(set(loc), key=lambda l: -pm[l])[:5]
for nm in arms:
    if nm == 'original':
        continue
    dw = rows[nm]['wis'] - base['wis']
    contrib = pd.Series(dw).groupby(loc).sum().sort_values()          # most negative = largest gain
    variants = {'full': np.ones(n, bool)}
    for s in SEASONS:
        variants[f'drop_season_{SEASON_LABEL[s]}'] = season != s
    variants['drop_top5_population_states'] = ~np.isin(loc, top_pop)
    for k in (1, 3, 5):
        variants[f'drop_top{k}_gain_states'] = ~np.isin(loc, contrib.index[:k])
    for vname, msk in variants.items():
        for sch in ['week', 'mbb4']:
            res = boot.ratio(sch, dw, mask=msk)
            extra = ','.join(contrib.index[:int(vname.split('top')[1].split('_')[0])]) if 'gain_states' in vname else (
                ','.join(top_pop) if 'population' in vname else '')
            loo_rows.append(dict(arm=nm, variant=vname, scheme=sch, n=int(msk.sum()), dropped=extra, **res))
    # leave-one-state-out range
    est = []
    for l in sorted(set(loc)):
        msk = loc != l
        est.append((l, float(dw[msk].mean())))
    est = sorted(est, key=lambda t: t[1])
    loo_rows.append(dict(arm=nm, variant='leave_one_state_out_range', scheme='point', n=n,
                         dropped=f'min at drop {est[0][0]}; max at drop {est[-1][0]}', est=est[0][1], lo=est[0][1], hi=est[-1][1],
                         se=np.nan, p_ge0=np.nan, n_draws=0))
pd.DataFrame(loo_rows).to_csv(RES / 'exp1_loo.csv', index=False)

# ------------------------------------------------------------------------------ Table 12 regenerated
t12 = []
for nm in ['uncond_sym', 'uncond_upper', 'hosp_gate_sym_020', 'hosp_accel_upper', 'ed_accel_sym', 'ed_pos_upper',
           'ed_loso_upper', 'ed_accel_upper']:
    r = rows[nm]

    def g(scope, met, sch):
        q = stats[(stats.arm == nm) & (stats.scope == scope) & (stats.metric == met) & (stats.scheme == sch)].iloc[0]
        return q.est, q.lo, q.hi
    rec = {'arm': nm, 'trigger_rate': trig[nm], 'all_wis': float(r['wis'].mean())}
    for sch in ['legacy', 'week', 'mbb2', 'mbb4', 'mbb8']:
        rec[f'd_all_{sch}'] = '%+.2f [%+.2f, %+.2f]' % g('all', 'd_wis', sch)
    rec['rel_all_week'] = '%+.1f%% [%+.1f, %+.1f]' % g('all', 'rel_wis', 'week')
    for ph_ in ['turn_peak', 'post_peak', 'stable']:
        m_ = ph == ph_
        rec[f'{ph_}_wis'] = float(r['wis'][m_].mean())
        rec[f'{ph_}_cov'] = float(r['cov'][m_].mean())
        rec[f'{ph_}_dWIS_week'] = '%+.1f [%+.1f, %+.1f]' % g('phase:' + ph_, 'd_wis', 'week')
    for s in SEASONS:
        rec[f'd_{SEASON_LABEL[s]}_legacy'] = '%+.2f [%+.2f, %+.2f]' % g(SEASON_LABEL[s], 'd_wis', 'legacy')
        rec[f'd_{SEASON_LABEL[s]}_week'] = '%+.2f [%+.2f, %+.2f]' % g(SEASON_LABEL[s], 'd_wis', 'week')
        rec[f'd_{SEASON_LABEL[s]}_mbb4'] = '%+.2f [%+.2f, %+.2f]' % g(SEASON_LABEL[s], 'd_wis', 'mbb4')
    t12.append(rec)
pd.DataFrame(t12).to_csv(RES / 'exp1_table12.csv', index=False)

# ------------------------------------------------------------------------------ row-level scores
rs = pd.DataFrame({'reference_date': e.reference_date, 'location': e.location, 'horizon': e.horizon,
                   'season': e.season, 'ph4': e.ph4, 'y': y})
for nm in arms:
    rs[f'wis__{nm}'] = rows[nm]['wis']
    rs[f'lwis__{nm}'] = rows[nm]['lwis']
    rs[f'cov__{nm}'] = rows[nm]['cov'].astype('float32')
rs.to_parquet(RES / 'exp1_rowscores_ensemble.parquet', compression='zstd', index=False)

# ------------------------------------------------------------------------------ summary + checks
foc = stats[(stats.arm == 'ed_accel_upper')]


def pick(scope, met, sch):
    q = foc[(foc.scope == scope) & (foc.metric == met) & (foc.scheme == sch)].iloc[0]
    return {k: float(q[k]) for k in ('est', 'lo', 'hi', 'p_ge0')}


summary = {
    'meta': run_meta(), 'n_rows': int(n), 'n_week_clusters': len(boot.wk_keys),
    'checks_vs_authors': {
        'focal_all_delta': float((rows['ed_accel_upper']['wis'] - base['wis']).mean()),
        'focal_all_delta_authors_saved': -2.9535,
        'focal_trigger_rate': trig['ed_accel_upper'], 'focal_trigger_authors': 0.1559,
        'orig_all_wis': float(base['wis'].mean()),
        'ed_loso_folds': loso_folds,
        'max_abs_stage_wis_diff_vs_rev_pkl': chk,
    },
    'focal': {f'{sc}_{sch}': pick(sc, 'd_wis', sch) for sc in scopes for sch in SCHEMES + ['legacy']},
    'focal_rel_wis_pct_week': pick('all', 'rel_wis', 'week'),
    'focal_season_share': {r_['season'] + '_' + r_['scheme']: r_['est'] for r_ in share_rows if r_['arm'] == 'ed_accel_upper' and r_['kind'] == 'share_of_total_delta'},
    'trigger_rates': trig,
}
save_json(summary, 'exp1_summary.json')
print('exp1 done', round(time.time() - t00), 's')
