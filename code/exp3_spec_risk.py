"""Experiment 3 (M1 / m4 / m5): specification risk of the post hoc design.

1. Pre-declared specification grid (written to exp3_grid_declaration.json BEFORE any spec is scored):
     ramp  x  gate  x  sign condition (b56 > 0 or not)  x  ED floor epsilon (ED gates only)  x  residual window (28 / 56 d)
   384 distinct specifications; the focal rule is one cell of the grid (ramp lin2t1, gate ed_accel, b56 > 0, 1e-3, 56 d).
   Note on provenance: the grid was written after the authors' three-season results were known (by the revision team),
   so it limits, but does not remove, researcher degrees of freedom.
2. Nested leave-one-season-out specification search: choose the specification on two seasons (objective: mean all-phase
   WIS, alternative objective: mean per-100,000 WIS), score it on the third season; pooled nested result with
   dependence-robust CIs; comparison with the fixed focal rule and with the in-hindsight best specification.
3. Epsilon sensitivity {1e-4, 1e-3, 1e-2} of the focal rule and off-season ED level versus epsilon (m4).
4. Gate precision / recall (m5): pre-peak recall, post-peak trigger rate, precision, recall of realised upper misses.
5. Out-of-development check on the 2026-27 weeks that exist in the pinned hub (all rows with truth, no event labels needed).
"""
import itertools
import time

from revlib import *  # noqa: F401,F403
from build_scoring_table import causal_b56, growth_table
from hub_io import season_of

t00 = time.time()
e = ensemble_panel()
n = len(e)
Q0 = e[QC].to_numpy(float)
y = e.y.to_numpy(float)
season = e.season.to_numpy()
ph = e.ph4.to_numpy()
pop = e.pop100k.to_numpy(float)
base = score_rows(Q0, y)

# ----------------------------------------------------------------------------- declaration
RAMP_GRID = ['lin2t1', 'full', 'step50', 'quad', 'sqrt', 'tail90']
GATE_GRID = ['ed_accel', 'ed_pos', 'ed_and_hosp_pos', 'ed_or_hosp_accel', 'hosp_accel', 'hosp_pos', 'hosp_thr020', 'none']
ED_GATES = {'ed_accel', 'ed_pos', 'ed_and_hosp_pos', 'ed_or_hosp_accel'}
BPOS_GRID = [True, False]
EPS_GRID = [1e-4, 1e-3, 1e-2]
WIN_GRID = [28, 56]
FOCAL = dict(ramp='lin2t1', gate='ed_accel', bpos=True, eps=1e-3, win=56)
specs = []
for ramp, gk, bp, win in itertools.product(RAMP_GRID, GATE_GRID, BPOS_GRID, WIN_GRID):
    for eps in (EPS_GRID if gk in ED_GATES else [None]):
        specs.append(dict(ramp=ramp, gate=gk, bpos=bp, eps=eps, win=win))
decl = {'declared_before_scoring': False, 'n_specs': len(specs), 'ramp_grid': RAMP_GRID, 'gate_grid': GATE_GRID,
        'bpos_grid': BPOS_GRID, 'eps_grid_ED_gates_only': EPS_GRID, 'window_days_grid': WIN_GRID, 'focal': FOCAL,
        'ramp_definitions': {k: [float(x) for x in v] for k, v in RAMPS.items()},
        'selection_objectives': ['mean all-phase WIS (primary)', 'mean per-100k WIS (alternative)'],
        'provenance_note': 'Grid written by the revision team after the three-season results were known; the nested '
                           'procedure therefore bounds the selection effect within this grid only.'}
save_json(decl, 'exp3_grid_declaration.json')

# ----------------------------------------------------------------------------- inputs per spec
rev = pd.read_pickle(P('out/rev.pkl'))
rev = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)][['reference_date', 'location', 'horizon', 'b28']]
e = e.merge(rev, on=['reference_date', 'location', 'horizon'], how='left', validate='1:1')
assert e.b28.notna().all()
bcols = {56: 'b56', 28: 'b28'}
ed_by_eps = {}
for eps in EPS_GRID:
    g = ed_growth(eps)
    m = e[['reference_date', 'location']].merge(g, on=['reference_date', 'location'], how='left')
    ed_by_eps[eps] = (m.ged0.to_numpy(float), m.ged1.to_numpy(float))
assert np.nanmax(np.abs(ed_by_eps[1e-3][0] - e.ged0.to_numpy(float))) < 1e-12
assert (np.isnan(ed_by_eps[1e-3][0]) == np.isnan(e.ged0.to_numpy(float))).all()


def run_spec(sp):
    g0_, g1_ = ed_by_eps[sp['eps']] if sp['eps'] is not None else (None, None)
    return apply_spec(e, Q0, gate_kind=sp['gate'], ramp=sp['ramp'], bpos=sp['bpos'], bcol=bcols[sp['win']], ged0=g0_, ged1=g1_)


W_ = np.zeros((len(specs), n), np.float32)
CV_ = np.zeros((len(specs), n), np.float32)
TR = np.zeros(len(specs))
for i, sp in enumerate(specs):
    Qt, on = run_spec(sp)
    r = score_rows(Qt, y)
    W_[i] = r['wis']
    CV_[i] = r['cov']
    TR[i] = on.mean()
print('scored', len(specs), 'specs', round(time.time() - t00), 's', flush=True)
focal_i = [i for i, s in enumerate(specs) if s == FOCAL][0]
w0 = base['wis'].astype(np.float32)
boot = Boot(e)

grid_rows = []
for i, sp in enumerate(specs):
    d = W_[i].astype(float) - base['wis']
    rec = dict(spec_id=i, **sp, trigger_rate=TR[i], d_all=float(d.mean()), is_focal=(i == focal_i))
    for s in SEASONS:
        rec[f'd_{SEASON_LABEL[s]}'] = float(d[season == s].mean())
    for p in ['turn_peak', 'post_peak', 'stable']:
        rec[f'd_{p}'] = float(d[ph == p].mean())
    rec['all_three_seasons_negative'] = bool(all(rec[f'd_{SEASON_LABEL[s]}'] < 0 for s in SEASONS))
    rec['d_all_per100k'] = float((d / pop).mean())
    grid_rows.append(rec)
G = pd.DataFrame(grid_rows)
G['rank_d_all'] = G.d_all.rank(method='min')
G['rank_d_all_per100k'] = G.d_all_per100k.rank(method='min')
G.to_csv(RES / 'exp3_grid_results.csv', index=False)

# ----------------------------------------------------------------------------- nested leave-one-season-out
def nested(objective):
    if objective == 'wis':
        scale = np.ones(n)
    else:
        scale = 1.0 / pop
    sel_w = np.zeros(n)
    folds = {}
    for sh in SEASONS:
        tr, te = season != sh, season == sh
        obj = (W_[:, tr] * scale[tr][None, :]).mean(1)
        best = int(np.argmin(obj))
        sel_w[te] = W_[best, te]
        te_obj = (W_[:, te] * scale[te][None, :]).mean(1)
        oracle = int(np.argmin(te_obj))
        folds[SEASON_LABEL[sh]] = {
            'selected_spec_id': best, 'selected_spec': specs[best], 'train_d_all': float((W_[best, tr] - base['wis'][tr]).mean()),
            'heldout_d_selected': float((W_[best, te] - base['wis'][te]).mean()),
            'heldout_d_focal': float((W_[focal_i, te] - base['wis'][te]).mean()),
            'heldout_d_oracle_best_in_hindsight': float((W_[oracle, te] - base['wis'][te]).mean()), 'oracle_spec': specs[oracle],
            'heldout_rank_of_selected_among_specs': int((te_obj < te_obj[best]).sum() + 1),
            'heldout_rank_of_focal_among_specs': int((te_obj < te_obj[focal_i]).sum() + 1),
            'selected_is_focal': best == focal_i,
            'heldout_share_of_specs_with_negative_delta': float(((W_[:, te] - base['wis'][te][None, :]).mean(1) < 0).mean()),
            'train_median_d_all_over_grid': float(np.median([(W_[j, tr] - base['wis'][tr]).mean() for j in range(len(specs))])),
        }
    return sel_w, folds


nested_out = {}
nested_stats = []
for objective in ['wis', 'wis_per100k']:
    sel_w, folds = nested(objective)
    d = sel_w - base['wis']
    d_f = W_[focal_i].astype(float) - base['wis']
    nested_out[objective] = {'folds': folds}
    for sc_name, msk in [('all', np.ones(n, bool))] + [(SEASON_LABEL[s], season == s) for s in SEASONS]:
        for sch in ['week', 'mbb4', 'mbb8']:
            for lab, v in [('nested_selected', d), ('focal_fixed', d_f)]:
                nested_stats.append(dict(objective=objective, arm=lab, scope=sc_name, scheme=sch, n=int(msk.sum()), **boot.ratio(sch, v, mask=msk)))
        nested_stats.append(dict(objective=objective, arm='nested_selected', scope=sc_name, scheme='legacy', n=int(msk.sum()), **boot.legacy(d, msk),
                                 se=np.nan, p_ge0=np.nan, n_draws=B_DRAWS))
    nested_out[objective]['pooled_nested_d_all'] = float(d.mean())
    nested_out[objective]['pooled_focal_d_all'] = float(d_f.mean())
    # selected-minus-focal contrast on the held-out rows
    for sch in ['week', 'mbb4']:
        nested_stats.append(dict(objective=objective, arm='nested_selected minus focal', scope='all', scheme=sch, n=n, **boot.ratio(sch, d - d_f)))
    # relative reduction of nested selection
    nested_out[objective]['rel_wis_pct_nested'] = float(100 * (sel_w.sum() / base['wis'].sum() - 1))
    # held-out phase means of nested forecasts
    nested_out[objective]['phase_delta'] = {p: float(d[ph == p].mean()) for p in PHASES}
pd.DataFrame(nested_stats).to_csv(RES / 'exp3_nested_loso.csv', index=False)
print('nested done', round(time.time() - t00), 's', flush=True)

# in-sample summary of the grid (specification sensitivity, winner's curse)
best_i = int(G.d_all.idxmin())
grid_summary = {
    'n_specs': len(specs), 'focal_spec_id': focal_i, 'focal_d_all': float(G.d_all[focal_i]), 'focal_rank_in_sample': int(G.rank_d_all[focal_i]),
    'best_in_sample_spec': specs[best_i], 'best_in_sample_d_all': float(G.d_all[best_i]),
    'grid_d_all_quantiles_min_q25_med_q75_max': [float(x) for x in np.quantile(G.d_all, [0, .25, .5, .75, 1])],
    'share_specs_negative_pooled': float((G.d_all < 0).mean()),
    'share_specs_negative_in_all_three_seasons': float(G.all_three_seasons_negative.mean()),
    'share_specs_better_than_focal': float((G.d_all < G.d_all[focal_i]).mean()),
    'share_ED_gate_specs_negative_in_all_three_seasons': float(G[G.gate.isin(ED_GATES)].all_three_seasons_negative.mean()),
    'by_ramp_median_d_all': G.groupby('ramp').d_all.median().to_dict(),
    'by_gate_median_d_all': G.groupby('gate').d_all.median().to_dict(),
    'by_bpos_median_d_all': {str(k): v for k, v in G.groupby('bpos').d_all.median().to_dict().items()},
    'by_window_median_d_all': {str(k): v for k, v in G.groupby('win').d_all.median().to_dict().items()},
    'by_eps_median_d_all_ED_gates': {str(k): v for k, v in G[G.gate.isin(ED_GATES)].groupby('eps').d_all.median().to_dict().items()},
    'upper_ramps_only_share_negative': float((G[G.ramp != 'full'].d_all < 0).mean()),
}
best_pc = best_i
for k in ['d_all', 'd_post_peak', 'd_turn_peak']:
    grid_summary[f'best_{k}'] = float(G[k][best_pc])
# focal vs the 10 best in-sample
top10 = G.nsmallest(10, 'd_all')[['spec_id', 'ramp', 'gate', 'bpos', 'eps', 'win', 'd_all', 'd_post_peak', 'trigger_rate', 'all_three_seasons_negative']]
top10.to_csv(RES / 'exp3_grid_top10.csv', index=False)

# ----------------------------------------------------------------------------- epsilon sensitivity + gate precision/recall
b56 = e.b56.to_numpy(float)
y_above = base['above'].astype(bool)
eps_rows = []
pr_rows = []
for eps in EPS_GRID:
    g0_, g1_ = ed_by_eps[eps]
    Qt, on = apply_spec(e, Q0, 'ed_accel', 'lin2t1', True, 'b56', g0_, g1_)
    r = score_rows(Qt, y)
    d = r['wis'] - base['wis']
    avail = np.isfinite(g0_) & np.isfinite(g1_)
    for sc_name, msk in [('all', np.ones(n, bool))] + [(SEASON_LABEL[s], season == s) for s in SEASONS] + [('phase:turn_peak', ph == 'turn_peak'), ('phase:post_peak', ph == 'post_peak'), ('phase:stable', ph == 'stable')]:
        for sch in ['week', 'mbb4', 'legacy']:
            res = boot.legacy(d, msk) if sch == 'legacy' else boot.ratio(sch, d, mask=msk)
            eps_rows.append(dict(eps=eps, scope=sc_name, scheme=sch, trigger_rate=float(on[msk].mean()), ed_available_share=float(avail[msk].mean()),
                                 prepeak_cov=float(r['cov'][ph == 'turn_peak'].mean()), **res))
    # gate precision/recall for this epsilon
for gname, spec_ in [('ED-accel & b56>0 (focal gate), eps=1e-4', ('ed_accel', True, 1e-4)), ('ED-accel & b56>0 (focal gate), eps=1e-3', ('ed_accel', True, 1e-3)),
                     ('ED-accel & b56>0 (focal gate), eps=1e-2', ('ed_accel', True, 1e-2)), ('ED-pos & b56>0, eps=1e-3', ('ed_pos', True, 1e-3)),
                     ('Hosp-accel & b56>0', ('hosp_accel', True, None)), ('Hosp-pos & b56>0', ('hosp_pos', True, None)),
                     ('Hosp g0>0.20 (authors Table 9 gate)', ('hosp_thr020', False, None)), ('b56>0 only (ungated)', ('none', True, None))]:
    gk, bp, eps = spec_
    g0_, g1_ = ed_by_eps[eps] if eps else (None, None)
    on = gate(e, gk, g0_, g1_)
    if bp:
        on = on & (b56 > 0)
    onf = on.astype(float)
    rec = {'gate': gname, 'overall_trigger_rate': float(on.mean())}
    for p in PHASES:
        m = ph == p
        rec[f'trigger_{p}'] = float(on[m].mean())
    pk = ph == 'turn_peak'
    # rates with week-cluster CI
    rec['recall_prepeak'] = float(on[pk].mean())
    c_ = boot.ratio('week', onf, mask=pk)
    rec['recall_prepeak_lo'], rec['recall_prepeak_hi'] = c_['lo'], c_['hi']
    c_ = boot.ratio('week', onf, mask=(ph == 'post_peak'))
    rec['trigger_post_peak_lo'], rec['trigger_post_peak_hi'] = c_['lo'], c_['hi']
    rec['precision_prepeak'] = float((on & pk).sum() / max(on.sum(), 1))
    c_ = boot.ratio('week', (on & pk).astype(float), onf)
    rec['precision_prepeak_lo'], rec['precision_prepeak_hi'] = c_['lo'], c_['hi']
    rec['base_rate_prepeak'] = float(pk.mean())
    rec['recall_upper_miss'] = float(on[y_above].mean())                       # P(trigger | y above the 95% upper bound)
    c_ = boot.ratio('week', onf, mask=y_above)
    rec['recall_upper_miss_lo'], rec['recall_upper_miss_hi'] = c_['lo'], c_['hi']
    rec['precision_upper_miss'] = float((on & y_above).sum() / max(on.sum(), 1))   # P(upper miss | trigger)
    c_ = boot.ratio('week', (on & y_above).astype(float), onf)
    rec['precision_upper_miss_lo'], rec['precision_upper_miss_hi'] = c_['lo'], c_['hi']
    rec['base_rate_upper_miss'] = float(y_above.mean())
    rec['fpr_stable'] = float(on[ph == 'stable'].mean())
    rec['fpr_post_peak'] = float(on[ph == 'post_peak'].mean())
    for s in SEASONS:
        ms = season == s
        rec[f'recall_prepeak_{SEASON_LABEL[s]}'] = float(on[ms & pk].mean())
        rec[f'trigger_post_peak_{SEASON_LABEL[s]}'] = float(on[ms & (ph == 'post_peak')].mean())
    pr_rows.append(rec)
pd.DataFrame(eps_rows).to_csv(RES / 'exp3_eps_sensitivity.csv', index=False)
pd.DataFrame(pr_rows).to_csv(RES / 'exp3_gate_precision_recall.csv', index=False)

# off-season ED level versus epsilon (m4): all non-US jurisdictions, weeks of Jun-Sep (northern off-season) and by month
ed = ed_series()
ed = ed[ed.location != 'US'].copy()
ed['month'] = ed.date.dt.month
off = ed[ed.month.isin([6, 7, 8, 9, 10])]
rows_off = []
for mth, gdf in off.groupby('month'):
    rows_off.append(dict(month=int(mth), n_obs=len(gdf), median_ED_prop=float(gdf.value.median()), p10=float(gdf.value.quantile(.1)),
                         p90=float(gdf.value.quantile(.9)), share_below_1e4=float((gdf.value < 1e-4).mean()),
                         share_below_1e3=float((gdf.value < 1e-3).mean()), share_below_1e2=float((gdf.value < 1e-2).mean())))
pd.DataFrame(rows_off).to_csv(RES / 'exp3_offseason_ed_levels.csv', index=False)
# off-season trigger noise: ED-accel rule fires on (jurisdiction, week) in Jun-Sep, by epsilon; and SD of growth
tr_rows = []
for eps in EPS_GRID:
    g = ed_growth(eps)
    g = g[g.location != 'US']
    g['month'] = g.reference_date.dt.month
    for lab, months in [('Jun-Sep (off-season)', [6, 7, 8, 9]), ('Dec-Feb (peak season)', [12, 1, 2])]:
        s_ = g[g.month.isin(months) & g.ged0.notna() & g.ged1.notna() & (g.reference_date >= '2023-06-01')]
        fire = (s_.ged0 > 0) & (s_.ged0 >= s_.ged1)
        tr_rows.append(dict(eps=eps, period=lab, n=len(s_), ED_accel_fire_rate=float(fire.mean()), ged0_sd=float(s_.ged0.std()),
                            ged0_median_abs=float(s_.ged0.abs().median()), ged0_gt_0p3_rate=float((s_.ged0 > 0.3).mean()),
                            median_ED_prop=float(ed[ed.month.isin(months)].value.median()), eps_over_median_ED=float(eps / ed[ed.month.isin(months)].value.median())))
pd.DataFrame(tr_rows).to_csv(RES / 'exp3_offseason_trigger_by_eps.csv', index=False)
print('eps / PR done', round(time.time() - t00), 's', flush=True)

# ----------------------------------------------------------------------------- 2026-27 out-of-development check
F_all = pd.read_parquet(P('out/forecasts_all.parquet'), filters=[('model', 'in', ['FluSight-ensemble', 'FluSight-baseline'])])
F_all = F_all[F_all.location != 'US'].copy()
truth = hosp_series().rename(columns={'date': 'target_end_date', 'value': 'y'})
F_all = F_all.merge(truth[truth.location != 'US'], on=['target_end_date', 'location'], how='left').dropna(subset=['y']).reset_index(drop=True)
F_all['model'] = F_all['model'].astype(str)
F_all['season'] = season_of(F_all.target_end_date).astype('int16')
QF = F_all[QC].to_numpy(float)
F_all['med_log'] = np.log1p(QF[:, 11])
F_all['r'] = np.log1p(F_all.y.to_numpy(float)) - F_all['med_log']
F_all['b56'] = np.clip(causal_b56(F_all), -1.5, 1.5)
F_all['b28'] = np.clip(causal_b56(F_all, window=28), -1.5, 1.5)
F_all = F_all[QF.max(axis=1) <= 1e6].reset_index(drop=True)
ed1 = growth_table(ed_series(), lambda v: np.log(np.clip(v, 0, None) + 1e-3)).rename(columns={'g0': 'ged0', 'g1': 'ged1'})
F_all = F_all.merge(ed1, on=['reference_date', 'location'], how='left').merge(growth_table(hosp_series(), np.log1p), on=['reference_date', 'location'], how='left')
# validation of the rebuilt causal b56 against the scoring table on the development seasons
chk = F_all[(F_all.model == 'FluSight-ensemble') & (F_all.season < 2026)].merge(
    e[['reference_date', 'location', 'horizon', 'b56']], on=['reference_date', 'location', 'horizon'], suffixes=('', '_tab'))
chk28 = F_all[(F_all.model == 'FluSight-ensemble') & (F_all.season < 2026)].merge(
    e[['reference_date', 'location', 'horizon', 'b28']], on=['reference_date', 'location', 'horizon'], suffixes=('', '_tab'))
b56_check = {'n_dev_rows_matched': int(len(chk)), 'max_abs_diff_b56_vs_scoring_table': float(np.abs(chk.b56 - chk.b56_tab).max()),
             'max_abs_diff_b28_vs_rev_pkl': float(np.abs(chk28.b28 - chk28.b28_tab).max())}
# the OOD code path (forecasts_all -> truth -> causal b56 -> ED growth) must reproduce the focal result on the development seasons
dv = F_all[(F_all.model == 'FluSight-ensemble') & (F_all.season < 2026)].reset_index(drop=True)
Qd = dv[QC].to_numpy(float)
Qdt, ond = apply_spec(dv, Qd, **TABLE12['ed_accel_upper'])
b56_check['focal_delta_on_dev_rows_via_OOD_path'] = float((score_rows(Qdt, dv.y.to_numpy(float))['wis'] - score_rows(Qd, dv.y.to_numpy(float))['wis']).mean())
b56_check['n_dev_rows_ood_path'] = int(len(dv))
print('OOD b56 validation', b56_check, flush=True)

best_spec = specs[best_i]
ood = {}
ood_rows = []
for model in ['FluSight-ensemble', 'FluSight-baseline']:
    o = F_all[(F_all.model == model) & (F_all.season == 2026)].reset_index(drop=True)
    if len(o) == 0:
        continue
    Qo = o[QC].to_numpy(float)
    yo = o.y.to_numpy(float)
    s0 = score_rows(Qo, yo)
    o['ref_key'] = o.reference_date.dt.strftime('%Y-%m-%d')
    o['season'] = 2026
    bo = Boot(o)
    arms_o = {'focal ED-accel+upper': dict(gate_kind='ed_accel', ramp='lin2t1', bpos=True),
              'Hosp-accel+upper': dict(gate_kind='hosp_accel', ramp='lin2t1', bpos=True),
              'uncond upper (b56>0)': dict(gate_kind='none', ramp='lin2t1', bpos=True),
              'ED-pos+upper': dict(gate_kind='ed_pos', ramp='lin2t1', bpos=True),
              'ED-accel+sym': dict(gate_kind='ed_accel', ramp='full', bpos=True),
              'uncond sym (log-shift)': dict(gate_kind='none', ramp='full', bpos=False)}
    info = {'model': model, 'n_rows': int(len(o)), 'n_reference_weeks': int(o.ref_key.nunique()),
            'reference_dates': sorted(o.ref_key.unique()), 'n_jurisdictions': int(o.location.nunique()),
            'rows_by_horizon': {int(k): int(v) for k, v in o.groupby('horizon').size().items()},
            'share_rows_b56_positive': float((o.b56 > 0).mean()), 'share_rows_ED_growth_available': float(o.ged0.notna().mean()),
            'orig_wis': float(s0['wis'].mean()), 'orig_cov95': float(s0['cov'].mean())}
    for an, sp in arms_o.items():
        Qt, on = apply_spec(o, Qo, **sp)
        r = score_rows(Qt, yo)
        d = r['wis'] - s0['wis']
        per_week = pd.Series(d).groupby(o.ref_key.to_numpy()).mean().round(4).to_dict()
        res = bo.ratio('week', d)
        ood_rows.append(dict(model=model, arm=an, n_rows=len(o), n_triggered=int(on.sum()), trigger_rate=float(on.mean()),
                             wis_orig=float(s0['wis'].mean()), wis_new=float(r['wis'].mean()), d_wis=float(d.mean()), rel_pct=float(100 * (r['wis'].sum() / s0['wis'].sum() - 1)),
                             ci_week_lo=res['lo'], ci_week_hi=res['hi'], n_week_clusters=int(o.ref_key.nunique()), n_weeks_with_trigger=int(pd.Series(on).groupby(o.ref_key.to_numpy()).any().sum()),
                             cov95_orig=float(s0['cov'].mean()), cov95_new=float(r['cov'].mean()), per_week_delta=json.dumps(per_week)))
    # in-hindsight best three-season specification (its own epsilon and residual window)
    bs = best_spec
    gg = ed_growth(bs['eps']) if bs['eps'] else None
    if gg is not None:
        mg = o[['reference_date', 'location']].merge(gg, on=['reference_date', 'location'], how='left')
        e0, e1 = mg.ged0.to_numpy(float), mg.ged1.to_numpy(float)
    else:
        e0 = e1 = None
    Qt, on = apply_spec(o, Qo, gate_kind=bs['gate'], ramp=bs['ramp'], bpos=bs['bpos'], bcol='b56' if bs['win'] == 56 else 'b28', ged0=e0, ged1=e1)
    r = score_rows(Qt, yo)
    d = r['wis'] - s0['wis']
    res = bo.ratio('week', d)
    ood_rows.append(dict(model=model, arm='best-in-sample 3-season spec: ' + json.dumps(bs), n_rows=len(o), n_triggered=int(on.sum()), trigger_rate=float(on.mean()),
                         wis_orig=float(s0['wis'].mean()), wis_new=float(r['wis'].mean()), d_wis=float(d.mean()), rel_pct=float(100 * (r['wis'].sum() / s0['wis'].sum() - 1)),
                         ci_week_lo=res['lo'], ci_week_hi=res['hi'], n_week_clusters=int(o.ref_key.nunique()),
                         n_weeks_with_trigger=int(pd.Series(on).groupby(o.ref_key.to_numpy()).any().sum()), cov95_orig=float(s0['cov'].mean()),
                         cov95_new=float(r['cov'].mean()), per_week_delta=json.dumps(pd.Series(d).groupby(o.ref_key.to_numpy()).mean().round(4).to_dict())))
    ood[model] = info
pd.DataFrame(ood_rows).to_csv(RES / 'exp3_out_of_development.csv', index=False)

# context: how far into the 2026-27 season are we (national admissions and ED level versus the same weeks of the development seasons)
us = hosp_series()
us = us[us.location == 'US'].set_index('date').value
edus = ed_series()
edus = edus[edus.location == 'US'].set_index('date').value
ctx = []
for yr, lab in [(2023, '2023-24'), (2024, '2024-25'), (2025, '2025-26'), (2026, '2026-27')]:
    w = pd.date_range(f'{yr}-10-10', f'{yr}-12-05', freq='7D')
    w = [d for d in us.index if (d >= pd.Timestamp(f'{yr}-10-07')) and (d <= pd.Timestamp(f'{yr}-12-05'))]
    ctx.append({'season': lab, 'weeks': len(w), 'median_US_weekly_flu_admissions_Oct7_Dec5': float(us.reindex(w).median()),
                'max_US_weekly_flu_admissions_Oct7_Dec5': float(us.reindex(w).max()),
                'median_US_ED_prop': float(edus.reindex([d for d in w if d in edus.index]).median())})
save_json({'check_b56_rebuild': b56_check, 'ood_info': ood, 'season_context_Oct7_to_Dec5': ctx,
           'labelled_rows_in_scoring_table_2026_ensemble_subnational': int(len(load_scoring(['FluSight-ensemble'], seasons=[2026]))),
           'note': 'Event labels in the scoring table for 2026-27 come from a truncated series and are not used; all rows with truth are scored.'},
          'exp3_out_of_development_info.json')

# ----------------------------------------------------------------------------- summary
summary = {'meta': run_meta(), 'grid': grid_summary, 'nested': nested_out, 'b56_rebuild_check': b56_check}
save_json(summary, 'exp3_summary.json')
print('exp3 done', round(time.time() - t00), 's')
