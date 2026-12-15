"""Experiment 2 (M3 / M6): what carries the gain, ED versus hospital trigger, and does it transfer to member models.

A. ED-vs-hospital paired contrasts on the ensemble (pooled and per season, week-cluster / block-bootstrap CIs).
B. Decomposition of the focal gain: upper-tail operator -> +b56>0 -> +hospital non-deceleration -> ED instead of hospital
   (telescoping chain with a CI for every increment), and leave-one-component-out from the focal rule.
C. Six arms on ALL models of the 2023-26 table (the 71 'qualifying' models = those with >= 200 pre-peak subnational rows,
   which include FluSight-ensemble and FluSight-baseline; all other models reported as a supplement):
   ED-accel/Hosp-accel x upper-tail/symmetric, unconditional upper, unconditional symmetric. Per-model deltas, median,
   share of models improved, split by whether the model declares ED/NSSP data in the hub metadata.
D. Lead-lag recomputed on levels, log-differences (growth) and detrended log series, with a moving-block bootstrap.
E. ROC-AUC of hospital vs ED growth (pre-peak vs post-peak / stable) with week-cluster CIs, incl. the paired difference.

Outputs: results/revision/exp2_*.csv, exp2_summary.json
"""
import time

from revlib import *  # noqa: F401,F403

t00 = time.time()
SCH = ['week', 'mbb2', 'mbb4', 'mbb8']
e = ensemble_panel()
n = len(e)
Q0 = e[QC].to_numpy(float)
y = e.y.to_numpy(float)
season = e.season.to_numpy()
ph = e.ph4.to_numpy()
pop = e.pop100k.to_numpy(float)
boot = Boot(e)
base = score_rows(Q0, y)

# ======================================================================================== A + B arms
SPECS = {
    'upper_any_sign': dict(gate_kind='none', ramp='lin2t1', bpos=False),
    'uncond_upper': dict(gate_kind='none', ramp='lin2t1', bpos=True),
    'hosp_pos_upper': dict(gate_kind='hosp_pos', ramp='lin2t1', bpos=True),
    'hosp_accel_upper': dict(gate_kind='hosp_accel', ramp='lin2t1', bpos=True),
    'ed_pos_upper': dict(gate_kind='ed_pos', ramp='lin2t1', bpos=True),
    'ed_accel_upper': dict(gate_kind='ed_accel', ramp='lin2t1', bpos=True),
    'ed_accel_upper_anysign': dict(gate_kind='ed_accel', ramp='lin2t1', bpos=False),
    'ed_accel_sym': dict(gate_kind='ed_accel', ramp='full', bpos=True),
    'hosp_accel_sym': dict(gate_kind='hosp_accel', ramp='full', bpos=True),
    'ed_pos_sym': dict(gate_kind='ed_pos', ramp='full', bpos=True),
    'hosp_pos_sym': dict(gate_kind='hosp_pos', ramp='full', bpos=True),
    'uncond_sym': dict(gate_kind='none', ramp='full', bpos=False),
    'uncond_sym_bpos': dict(gate_kind='none', ramp='full', bpos=True),
    'ed_accel_step50': dict(gate_kind='ed_accel', ramp='step50', bpos=True),
    'hosp_accel_step50': dict(gate_kind='hosp_accel', ramp='step50', bpos=True),
}
S = {'original': base}
trig = {}
for nm, sp in SPECS.items():
    Qt, on = apply_spec(e, Q0, **sp)
    S[nm] = score_rows(Qt, y)
    trig[nm] = float(on.mean())

scopes = {'all': np.ones(n, bool)}
for s in SEASONS:
    scopes[SEASON_LABEL[s]] = season == s
for p in ['turn_peak', 'post_peak', 'stable']:
    scopes['phase:' + p] = ph == p


def contrast_rows(tag, a, b_, kind):
    """a minus b_ (negative = a better) for WIS count / per100k / logWIS, every scope and scheme."""
    out = []
    da, db = S[a], S[b_]
    dw = da['wis'] - db['wis']
    mets = {'d_wis': dw, 'd_wis_per100k': dw / pop, 'd_logwis': da['lwis'] - db['lwis']}
    for sc_name, msk in scopes.items():
        for met, v in mets.items():
            for sch in SCH:
                out.append(dict(contrast=tag, kind=kind, a=a, b=b_, scope=sc_name, metric=met, scheme=sch,
                                n=int(msk.sum()), **boot.ratio(sch, v, mask=msk)))
        out.append(dict(contrast=tag, kind=kind, a=a, b=b_, scope=sc_name, metric='d_wis', scheme='legacy',
                        n=int(msk.sum()), **boot.legacy(dw, msk), se=np.nan, p_ge0=np.nan, n_draws=B_DRAWS))
        # relative: sum(a)/sum(b) - 1
        for sch in SCH:
            d = boot.draws_ratio(sch, da['wis'], db['wis'], mask=msk) - 1
            out.append(dict(contrast=tag, kind=kind, a=a, b=b_, scope=sc_name, metric='rel_wis_pct', scheme=sch, n=int(msk.sum()),
                            est=float(100 * (da['wis'][msk].sum() / db['wis'][msk].sum() - 1)),
                            lo=float(100 * np.quantile(d, .025)), hi=float(100 * np.quantile(d, .975)),
                            se=float(100 * d.std(ddof=1)), p_ge0=float((d >= 0).mean()), n_draws=len(d)))
    return out


rows = []
# A. ED vs hospital (same operator, same b56 condition, only the trigger differs)
for tag, a, b_ in [('ED-accel minus Hosp-accel (upper-tail)', 'ed_accel_upper', 'hosp_accel_upper'),
                   ('ED-pos minus Hosp-pos (upper-tail)', 'ed_pos_upper', 'hosp_pos_upper'),
                   ('ED-accel minus Hosp-accel (symmetric)', 'ed_accel_sym', 'hosp_accel_sym'),
                   ('ED-pos minus Hosp-pos (symmetric)', 'ed_pos_sym', 'hosp_pos_sym'),
                   ('ED-accel minus Hosp-accel (step50 ramp)', 'ed_accel_step50', 'hosp_accel_step50')]:
    rows += contrast_rows(tag, a, b_, 'ED_vs_hospital')
# B1. telescoping chain: each step minus its predecessor, and each arm minus the original
chain = [('1 upper-tail operator, any sign of b56', 'original', 'upper_any_sign'),
         ('2 + require b56 > 0', 'upper_any_sign', 'uncond_upper'),
         ('3 + hospital growth > 0 and non-decelerating', 'uncond_upper', 'hosp_accel_upper'),
         ('4 hospital trigger replaced by ED trigger (ED increment)', 'hosp_accel_upper', 'ed_accel_upper')]
for tag, prev, cur in chain:
    rows += contrast_rows('chainA ' + tag, cur, prev, 'decomposition_chain')
# alternative ordering: ED trigger first
chainB = [('1 upper-tail operator, any sign of b56', 'original', 'upper_any_sign'),
          ('2 + require b56 > 0', 'upper_any_sign', 'uncond_upper'),
          ('3 + ED growth > 0', 'uncond_upper', 'ed_pos_upper'),
          ('4 + ED non-deceleration', 'ed_pos_upper', 'ed_accel_upper')]
for tag, prev, cur in chainB:
    rows += contrast_rows('chainB ' + tag, cur, prev, 'decomposition_chain')
rows += contrast_rows('total: focal minus original', 'ed_accel_upper', 'original', 'decomposition_total')
rows += contrast_rows('total: hosp-accel upper minus original', 'hosp_accel_upper', 'original', 'decomposition_total')
# B2. leave-one-component-out from the focal rule
for tag, a in [('drop upper ramp (-> symmetric)', 'ed_accel_sym'), ('drop b56>0 condition', 'ed_accel_upper_anysign'),
               ('drop non-deceleration (ED growth > 0 only)', 'ed_pos_upper'), ('drop ED trigger (-> hospital accel)', 'hosp_accel_upper'),
               ('drop all gates (unconditional upper, b56>0)', 'uncond_upper')]:
    rows += contrast_rows('LOCO focal: ' + tag, a, 'ed_accel_upper', 'leave_one_component_out')
# every arm vs original, for the share-of-gain table
for nm in SPECS:
    rows += contrast_rows('arm minus original: ' + nm, nm, 'original', 'arm_vs_original')
ca = pd.DataFrame(rows)
ca.to_csv(RES / 'exp2_contrasts.csv', index=False)
print('A/B done', round(time.time() - t00), 's', flush=True)

# share of the focal gain carried by each chain step (point estimates and bootstrap for the ratio)
tot = S['ed_accel_upper']['wis'] - base['wis']
sh = []
for lab, prev, cur in chain:
    inc = S[cur]['wis'] - S[prev]['wis']
    for sch in ['week', 'mbb4']:
        dr = boot.draws_ratio(sch, inc, tot)
        sh.append(dict(chain='A', step=lab, scheme=sch, increment=float(inc.mean()), share_of_total=float(inc.sum() / tot.sum()),
                       lo=float(np.quantile(dr, .025)), hi=float(np.quantile(dr, .975))))
for lab, prev, cur in chainB:
    inc = S[cur]['wis'] - S[prev]['wis']
    for sch in ['week', 'mbb4']:
        dr = boot.draws_ratio(sch, inc, tot)
        sh.append(dict(chain='B', step=lab, scheme=sch, increment=float(inc.mean()), share_of_total=float(inc.sum() / tot.sum()),
                       lo=float(np.quantile(dr, .025)), hi=float(np.quantile(dr, .975))))
pd.DataFrame(sh).to_csv(RES / 'exp2_decomposition_share.csv', index=False)

# per-season share of ED increment, post-peak phase costs of each arm
phase_rows = []
for nm in ['original'] + list(SPECS):
    for p in PHASES:
        m_ = ph == p
        phase_rows.append(dict(arm=nm, phase=p, n=int(m_.sum()), wis=float(S[nm]['wis'][m_].mean()), cov95=float(S[nm]['cov'][m_].mean()),
                               trigger_rate=trig.get(nm, 0.0)))
pd.DataFrame(phase_rows).to_csv(RES / 'exp2_arm_phase_means.csv', index=False)

# per-cell paired skill: ED trigger vs hospital trigger (median over jurisdiction-seasons of 1 - WIS_ED / WIS_Hosp)
cells = pd.Categorical(e.location.astype(str) + '|' + e.season.astype(str)).codes.astype(np.int64)
ncell = cells.max() + 1
sk = []
for tag, a, b_ in [('ED-accel vs Hosp-accel (upper)', 'ed_accel_upper', 'hosp_accel_upper')]:
    for sc_name in ['all'] + [SEASON_LABEL[s] for s in SEASONS]:
        for sch in ['week', 'mbb4']:
            sk.append(dict(contrast=tag, scope=sc_name, scheme=sch,
                           **cell_skill_stats(boot, sch, S[a]['wis'], S[b_]['wis'], cells, ncell, mask=scopes[sc_name])))
pd.DataFrame(sk).to_csv(RES / 'exp2_ed_vs_hosp_cell_skill.csv', index=False)

# ======================================================================================== C. all models
print('loading all models', flush=True)
pa = prep_panel(load_scoring(None))
na = len(pa)
Qa = pa[QC].to_numpy(float)
ya = pa.y.to_numpy(float)
models = sorted(pa.model.unique())
mcode = pd.Categorical(pa.model, categories=models).codes.astype(np.int64)
M = len(models)
bootA = Boot(pa)
w0a = score_rows(Qa, ya)['wis']
l0a = score_rows(Qa, ya)['lwis']
n_pk = pd.Series(pa.ph4.to_numpy() == 'turn_peak').groupby(mcode).sum().reindex(range(M)).to_numpy()
rows_per_model = np.bincount(mcode, minlength=M)
in71 = n_pk >= 200
print('models', M, 'qualifying (>=200 pre-peak non-US rows):', int(in71.sum()), flush=True)
meta = pd.read_csv(P('out/model_metadata.csv'))
meta = meta.set_index('model')
uses_ed = np.array([meta.loc[m, 'uses_ed'] if m in meta.index else 'unknown' for m in models])
designated = np.array([bool(meta.loc[m, 'designated_model']) if m in meta.index else None for m in models], dtype=object)

MODEL_ARMS = {k: SPECS[k] for k in ['ed_accel_upper', 'hosp_accel_upper', 'ed_accel_sym', 'hosp_accel_sym',
                                    'uncond_upper', 'uncond_sym', 'ed_pos_upper', 'hosp_pos_upper']}
cidA, WA = bootA.scheme('week')
ncl = WA.shape[1]
cid_m = lambda v: np.bincount(cidA * M + mcode, weights=v, minlength=ncl * M).reshape(ncl, M)
S0 = cid_m(w0a)
C0 = cid_m(np.ones(na))
model_res = {}
per_model = pd.DataFrame({'model': models, 'uses_ed_metadata': uses_ed, 'qualifying_71': in71, 'n_rows': rows_per_model,
                          'n_turn_peak': n_pk, 'orig_wis': S0.sum(0) / C0.sum(0)})
draw_rel = {}
trig_m = {}
for nm, sp in MODEL_ARMS.items():
    Qt, on = apply_spec(pa, Qa, **sp)
    wt = score_rows(Qt, ya)['wis']
    St = cid_m(wt)
    rel_pt = St.sum(0) / S0.sum(0) - 1
    d_pt = (St.sum(0) - S0.sum(0)) / C0.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        D = (WA @ St) / (WA @ S0) - 1                # B x M, relative change of mean WIS
    draw_rel[nm] = D
    per_model[f'{nm}__delta'] = d_pt
    per_model[f'{nm}__rel_pct'] = 100 * rel_pt
    per_model[f'{nm}__rel_lo'] = 100 * np.nanquantile(D, .025, axis=0)
    per_model[f'{nm}__rel_hi'] = 100 * np.nanquantile(D, .975, axis=0)
    per_model[f'{nm}__trigger'] = np.bincount(mcode, weights=on.astype(float), minlength=M) / rows_per_model
    del Qt, wt
    print('model arm', nm, round(time.time() - t00), 's', flush=True)
per_model.to_csv(RES / 'exp2_per_model.csv', index=False)

sets = {'qualifying_71': in71, 'qualifying_71_excl_ensemble_baseline': in71 & ~np.isin(models, ['FluSight-ensemble', 'FluSight-baseline']),
        'all_models_with_rows': rows_per_model > 0}
ed_yes = uses_ed == 'yes'
ed_no = uses_ed == 'no'
agg = []
for nm in MODEL_ARMS:
    D = draw_rel[nm]
    pt = per_model[f'{nm}__rel_pct'].to_numpy() / 100
    for sname, sm in sets.items():
        for sub, ms in [('all', sm), ('declare_ED', sm & ed_yes), ('no_ED', sm & ed_no)]:
            if ms.sum() == 0:
                continue
            med_d = np.nanmedian(D[:, ms], axis=1)
            shr_d = np.nanmean(D[:, ms] < 0, axis=1)
            agg.append(dict(arm=nm, model_set=sname, subset=sub, n_models=int(ms.sum()),
                            median_rel_pct=100 * float(np.nanmedian(pt[ms])), median_lo=100 * float(np.quantile(med_d, .025)),
                            median_hi=100 * float(np.quantile(med_d, .975)),
                            share_improved=float(np.mean(pt[ms] < 0)), share_lo=float(np.quantile(shr_d, .025)),
                            share_hi=float(np.quantile(shr_d, .975)),
                            n_improved=int((pt[ms] < 0).sum()), mean_rel_pct=100 * float(np.nanmean(pt[ms])),
                            min_rel_pct=100 * float(np.nanmin(pt[ms])), max_rel_pct=100 * float(np.nanmax(pt[ms]))))
    # difference in median between models that declare ED and those that do not
    for sname in ['qualifying_71']:
        ma, mb = sets[sname] & ed_yes, sets[sname] & ed_no
        dd = np.nanmedian(D[:, ma], axis=1) - np.nanmedian(D[:, mb], axis=1)
        agg.append(dict(arm=nm, model_set=sname, subset='median(declare_ED) - median(no_ED)', n_models=int(ma.sum() + mb.sum()),
                        median_rel_pct=100 * float(np.nanmedian(pt[ma]) - np.nanmedian(pt[mb])), median_lo=100 * float(np.quantile(dd, .025)),
                        median_hi=100 * float(np.quantile(dd, .975)), share_improved=np.nan, share_lo=np.nan, share_hi=np.nan,
                        n_improved=np.nan, mean_rel_pct=np.nan, min_rel_pct=np.nan, max_rel_pct=np.nan))
# ED-vs-hospital within model: per-model difference of relative changes
for a, b_ in [('ed_accel_upper', 'hosp_accel_upper'), ('ed_accel_sym', 'hosp_accel_sym'), ('ed_pos_upper', 'hosp_pos_upper')]:
    D = draw_rel[a] - draw_rel[b_]
    pt = (per_model[f'{a}__rel_pct'] - per_model[f'{b_}__rel_pct']).to_numpy() / 100
    for sname in ['qualifying_71', 'qualifying_71_excl_ensemble_baseline']:
        for sub, ms in [('all', sets[sname]), ('declare_ED', sets[sname] & ed_yes), ('no_ED', sets[sname] & ed_no)]:
            med_d = np.nanmedian(D[:, ms], axis=1)
            shr_d = np.nanmean(D[:, ms] < 0, axis=1)
            agg.append(dict(arm=f'{a} MINUS {b_}', model_set=sname, subset=sub, n_models=int(ms.sum()),
                            median_rel_pct=100 * float(np.nanmedian(pt[ms])), median_lo=100 * float(np.quantile(med_d, .025)),
                            median_hi=100 * float(np.quantile(med_d, .975)), share_improved=float(np.mean(pt[ms] < 0)),
                            share_lo=float(np.quantile(shr_d, .025)), share_hi=float(np.quantile(shr_d, .975)),
                            n_improved=int((pt[ms] < 0).sum()), mean_rel_pct=100 * float(np.nanmean(pt[ms])),
                            min_rel_pct=100 * float(np.nanmin(pt[ms])), max_rel_pct=100 * float(np.nanmax(pt[ms]))))
pd.DataFrame(agg).to_csv(RES / 'exp2_model_aggregate.csv', index=False)
del Qa, pa
print('C done', round(time.time() - t00), 's', flush=True)

# ======================================================================================== D. lead-lag
H = hosp_series()
H = H[H.location != 'US']
E_ = ed_series()
E_ = E_[E_.location != 'US']
common = sorted(set(H.location) & set(E_.location))
dates = sorted(set(H.date) & set(E_.date))
Hw = H[H.location.isin(common) & H.date.isin(dates)].pivot(index='location', columns='date', values='value').reindex(common)
Ew = E_[E_.location.isin(common) & E_.date.isin(dates)].pivot(index='location', columns='date', values='value').reindex(common)
Hw = Hw[dates].to_numpy(float)
Ew = Ew[dates].to_numpy(float)
dts = pd.DatetimeIndex(dates)
J, T = Hw.shape
EPS = 1e-3
lH, lE = np.log1p(Hw), np.log(np.clip(Ew, 0, None) + EPS)


def hp(x, k=4):
    """x minus centred moving average (+-k weeks), NaN where < k+1 points."""
    df = pd.DataFrame(x.T)
    ma = df.rolling(2 * k + 1, center=True, min_periods=k + 1).mean()
    return (df - ma).to_numpy().T


TRANS = {
    'levels_raw': (Hw, Ew),
    'levels_log': (lH, lE),
    'diff_log_growth': (np.diff(lH, axis=1, prepend=np.nan), np.diff(lE, axis=1, prepend=np.nan)),
    'detrended_log_ma9': (hp(lH), hp(lE)),
    'detrended_growth_ma9': (hp(np.diff(lH, axis=1, prepend=np.nan)), hp(np.diff(lE, axis=1, prepend=np.nan))),
}
LAGS = [-3, -2, -1, 0, 1, 2, 3]       # L > 0: ED leads hospital by L weeks, corr(H_t, ED_{t-L})


def corr_nan(a, b, axis=-1):
    m = np.isfinite(a) & np.isfinite(b)
    n_ = m.sum(axis)
    a_ = np.where(m, a, 0.0)
    b_ = np.where(m, b, 0.0)
    ma = a_.sum(axis) / np.maximum(n_, 1)
    mb = b_.sum(axis) / np.maximum(n_, 1)
    da = np.where(m, a - np.expand_dims(ma, axis), 0.0)
    db = np.where(m, b - np.expand_dims(mb, axis), 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = (da * db).sum(axis) / np.sqrt((da ** 2).sum(axis) * (db ** 2).sum(axis))
    r = np.where(n_ >= 8, r, np.nan)
    return r


win_masks = {'full_2022-10_to_2026-12': np.ones(T, bool),
             'eval_seasons_2023-08_to_2026-07': (dts >= '2023-08-01') & (dts < '2026-08-01')}
rng = np.random.default_rng(SEED + 11)
BLK = 4
ll_rows = []
ll_best = []
for wname, wm in win_masks.items():
    tidx = np.flatnonzero(wm)
    Tw = len(tidx)
    k_ = int(np.ceil(Tw / BLK))
    starts = rng.integers(0, Tw - BLK + 1, size=(B_DRAWS, k_))
    bidx = (starts[:, :, None] + np.arange(BLK)[None, None, :]).reshape(B_DRAWS, -1)[:, :Tw]   # positions in tidx
    for tname, (XH, XE) in TRANS.items():
        XHw, XEw = XH[:, tidx], None
        point = {}
        draws = {}
        for L in LAGS:
            # partner series: E at absolute index tidx - L
            j = tidx - L
            okj = (j >= 0) & (j < T)
            XEl = np.where(okj[None, :], XE[:, np.clip(j, 0, T - 1)], np.nan)
            point[L] = corr_nan(XHw, XEl, axis=1)                   # per jurisdiction
            dr = np.empty((B_DRAWS, J))
            for c0 in range(0, B_DRAWS, 250):
                ii = bidx[c0:c0 + 250]
                a = XHw[:, ii]                                       # J x chunk x Tw
                b_ = XEl[:, ii]
                dr[c0:c0 + 250] = corr_nan(a, b_, axis=2).T
            draws[L] = np.nanmean(dr, axis=1)
        pm_ = {L: float(np.nanmean(point[L])) for L in LAGS}
        for L in LAGS:
            ll_rows.append(dict(window=wname, transform=tname, lag_weeks_ED_leads=L, mean_corr=pm_[L],
                                lo=float(np.quantile(draws[L], .025)), hi=float(np.quantile(draws[L], .975)),
                                n_jurisdictions=int(np.isfinite(point[L]).sum())))
        for L in (1, 2, -1):
            dd = draws[L] - draws[0]
            ll_rows.append(dict(window=wname, transform=tname, lag_weeks_ED_leads=f'corr(L={L})-corr(L=0)', mean_corr=pm_[L] - pm_[0],
                                lo=float(np.quantile(dd, .025)), hi=float(np.quantile(dd, .975)), n_jurisdictions=int(np.isfinite(point[0]).sum())))
        P_ = np.stack([point[L] for L in LAGS], axis=1)
        ok = np.isfinite(P_).all(1)
        am = np.array(LAGS)[np.argmax(P_[ok], axis=1)]
        ll_best.append(dict(window=wname, transform=tname, n_jurisdictions=int(ok.sum()), share_ED_leads=float((am > 0).mean()),
                            share_same_week=float((am == 0).mean()), share_ED_lags=float((am < 0).mean()),
                            mean_best_lag=float(am.mean()), median_best_lag=float(np.median(am))))
        print('lead-lag', wname, tname, {L: round(pm_[L], 4) for L in LAGS}, flush=True)
pd.DataFrame(ll_rows).to_csv(RES / 'exp2_lead_lag.csv', index=False)
pd.DataFrame(ll_best).to_csv(RES / 'exp2_lead_lag_best_lag.csv', index=False)

# ======================================================================================== E. AUC with week-cluster CIs
cid, W = boot.scheme('week')
cid4, W4 = boot.scheme('mbb4')


def wauc(sig, pos, neg, Wm, cidr, chunk=250):
    """Weighted ROC-AUC draws (pos vs neg rows, finite signal); returns (point, draws)."""
    m = (pos | neg) & np.isfinite(sig)
    s = sig[m]
    isp = pos[m]
    c = cidr[m]
    order = np.argsort(s, kind='stable')
    s, isp, c = s[order], isp[order], c[order]
    newg = np.r_[True, s[1:] != s[:-1]]
    gstart = np.flatnonzero(newg)

    def auc_from_w(wr):
        Pw = wr * isp
        Nw = wr * (~isp)
        Pg = np.add.reduceat(Pw, gstart, axis=-1)
        Ng = np.add.reduceat(Nw, gstart, axis=-1)
        cumN = np.cumsum(Ng, axis=-1) - Ng
        return (Pg * (cumN + 0.5 * Ng)).sum(-1) / (Pg.sum(-1) * Ng.sum(-1))
    point = float(auc_from_w(np.ones(len(s))))
    dr = []
    for c0 in range(0, Wm.shape[0], chunk):
        dr.append(auc_from_w(Wm[c0:c0 + chunk][:, c]))
    return point, np.concatenate(dr)


auc_rows = []
g0 = e.g0.to_numpy(float)
ged0 = e.ged0.to_numpy(float)
both = np.isfinite(g0) & np.isfinite(ged0)
for comp_name, neg_phase in [('turn_peak_vs_post_peak', 'post_peak'), ('turn_peak_vs_stable', 'stable')]:
    for sc_name in ['all'] + [SEASON_LABEL[s] for s in SEASONS]:
        sm = scopes[sc_name]
        pos = sm & (ph == 'turn_peak')
        neg = sm & (ph == neg_phase)
        for sch, (Wm, cr) in {'week': (W, cid), 'mbb4': (W4, cid4)}.items():
            res = {}
            for lab, sig, restrict in [('hosp_g0', g0, False), ('ed_ged0', ged0, False), ('hosp_g0_common', g0, True), ('ed_ged0_common', ged0, True)]:
                msk = both if restrict else np.ones(n, bool)
                res[lab] = wauc(sig, pos & msk, neg & msk, Wm, cr)
                dv = res[lab][1][np.isfinite(res[lab][1])]          # draws lacking one class are undefined and dropped
                auc_rows.append(dict(comparison=comp_name, scope=sc_name, scheme=sch, signal=lab, auc=res[lab][0],
                                     lo=float(np.quantile(dv, .025)), hi=float(np.quantile(dv, .975)), n_valid_draws=int(len(dv)),
                                     n_pos=int((pos & msk & np.isfinite(sig)).sum()), n_neg=int((neg & msk & np.isfinite(sig)).sum())))
            dd = res['ed_ged0_common'][1] - res['hosp_g0_common'][1]
            dd = dd[np.isfinite(dd)]
            auc_rows.append(dict(comparison=comp_name, scope=sc_name, scheme=sch, signal='ED minus hosp (common rows)',
                                 auc=res['ed_ged0_common'][0] - res['hosp_g0_common'][0], lo=float(np.quantile(dd, .025)),
                                 hi=float(np.quantile(dd, .975)), n_valid_draws=int(len(dd)), n_pos=int((pos & both).sum()), n_neg=int((neg & both).sum())))
pd.DataFrame(auc_rows).to_csv(RES / 'exp2_auc.csv', index=False)

# ======================================================================================== summary
def g_(tag, scope, metric, sch):
    q = ca[(ca.contrast == tag) & (ca.scope == scope) & (ca.metric == metric) & (ca.scheme == sch)].iloc[0]
    return {k: float(q[k]) for k in ('est', 'lo', 'hi')}


ed_h = 'ED-accel minus Hosp-accel (upper-tail)'
summary = {
    'meta': run_meta(), 'n_models_with_rows': M, 'n_qualifying_71': int(in71.sum()),
    'qualifying_includes_ensemble_and_baseline': bool(in71[models.index('FluSight-ensemble')] and in71[models.index('FluSight-baseline')]),
    'n_qualifying_declaring_ED': int((in71 & ed_yes).sum()), 'n_qualifying_not_declaring_ED': int((in71 & ed_no).sum()),
    'n_qualifying_metadata_missing': int((in71 & (uses_ed == 'unknown')).sum()),
    'trigger_rates_ensemble': trig,
    'ed_minus_hosp_all': {sch: g_(ed_h, 'all', 'd_wis', sch) for sch in SCH + ['legacy']},
    'ed_minus_hosp_by_season_week': {sc: g_(ed_h, sc, 'd_wis', 'week') for sc in [SEASON_LABEL[s] for s in SEASONS]},
}
save_json(summary, 'exp2_summary.json')
print('exp2 done', round(time.time() - t00), 's')
