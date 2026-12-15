"""Experiment 4 (M4): how much pre-peak undercoverage is produced by retrospective peak labelling alone?

Nulls (all scored on exactly the ensemble's (jurisdiction, origin, horizon) keys and the SAME retrospective phase labels):
  * oracle null  : the authors' calibrated_peak_null (robustness_extra.py), re-run unchanged (100 simulations, its own seed);
  * FluSight-baseline : the hub's own causal baseline forecasts (scoring table);
  * RW-log       : random walk on log1p; centre = last observed week (t - 7); quantiles of the k-step log change from the
                   jurisdiction's own past (expanding window, k = h + 1), empirical, pooled fallback when < 40 observations;
  * damped-trend : log1p level + damped trend; (damping phi, trend window m) chosen at each origin by minimum pooled
                   squared k-step error on data observable at that origin; residual quantiles from the same past errors.
Everything for RW-log and damped-trend uses only truth observed up to week t - 7 (the same information set as b56 and g0).

Then origin-observable stratification (hospital growth g0, ED growth g_ED0, forecast-implied growth per week) with pre-peak vs
deficit tables for the ensemble and every null, and the position of the ensemble among all models.
"""
import time
from types import SimpleNamespace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from revlib import *  # noqa: F401,F403

def scored_quantiles(Q):
    return np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)


def build_panel():
    t00 = time.time()
    e = ensemble_panel()
    n = len(e)
    Q0 = e[QC].to_numpy(float)
    y = e.y.to_numpy(float)
    season = e.season.to_numpy()
    ph = e.ph4.to_numpy()
    H = hosp_series()
    H = H[H.location != 'US']
    dates = pd.date_range(H.date.min(), H.date.max(), freq='7D')
    locs = sorted(H.location.unique())
    Y = H.pivot(index='location', columns='date', values='value').reindex(index=locs, columns=dates).to_numpy(float)
    L = np.log1p(Y)
    J, T = L.shape
    d2i = {d: i for i, d in enumerate(dates)}
    lj = {l: i for i, l in enumerate(locs)}
    LV = LEV
    NMIN = 40

    # row keys -> (jurisdiction index, last observed index I = idx(t - 7), step k = h + 1)
    jr = e.location.map(lj).to_numpy()
    Ir = np.array([d2i[d - pd.Timedelta(days=7)] for d in e.reference_date])
    kr = e.horizon.to_numpy(int) + 1
    last = L[jr, Ir]
    assert np.isfinite(last).all()

    # ============================================================ RW-log
    Dk = {}
    for k in range(1, 5):
        D = np.full((J, T), np.nan)
        D[:, :T - k] = L[:, k:] - L[:, :T - k]        # D[j, i] = l(i + k) - l(i), known once i + k <= I
        Dk[k] = D


    def emp_q(sample_rows, pooled_rows):
        out = np.empty((len(sample_rows), len(LV)))
        for r_, s in enumerate(sample_rows):
            s = s[np.isfinite(s)]
            if len(s) < NMIN:
                s = pooled_rows
            out[r_] = np.quantile(s, LV)
        return out


    def rw_quantiles():
        Qrw = np.zeros((n, 23))
        for I in sorted(set(Ir)):
            for k in range(1, 5):
                m = (Ir == I) & (kr == k)
                if not m.any():
                    continue
                D = Dk[k][:, :max(I - k + 1, 0)]
                pooled = D.ravel()
                pooled = pooled[np.isfinite(pooled)]
                qj = emp_q([D[j] for j in range(J)], pooled)           # J x 23
                Qrw[m] = L[jr[m], I][:, None] + qj[jr[m]]
        return np.expm1(Qrw)


    Q_rw = rw_quantiles()
    print('RW-log done', round(time.time() - t00), 's', flush=True)

    # ============================================================ damped trend
    PHI = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    MW = [1, 2, 3]
    Ak = {(phi, k): sum(phi ** j for j in range(1, k + 1)) for phi in PHI for k in range(1, 5)}
    Eall = {}
    for m_ in MW:
        g = np.full((J, T), np.nan)
        g[:, m_:] = (L[:, m_:] - L[:, :T - m_]) / m_            # g[j, i] = (l(i) - l(i-m)) / m, observable at i
        for phi in PHI:
            for k in range(1, 5):
                E = np.full((J, T), np.nan)
                E[:, :T - k] = L[:, k:] - (L[:, :T - k] + Ak[(phi, k)] * g[:, :T - k])
                Eall[(phi, m_, k)] = E
    CS = {key: np.cumsum(np.nansum(E ** 2, axis=0)) for key, E in Eall.items()}      # cumulative over i of sum_j e^2


    def loss(phi, m_, I):
        return sum(CS[(phi, m_, k)][I - k] for k in range(1, 5) if I - k >= 0)


    Q_dt = np.zeros((n, 23))
    chosen = {}
    for I in sorted(set(Ir)):
        best = min(((loss(phi, m_, I), phi, m_) for phi in PHI for m_ in MW))
        _, phi, m_ = best
        chosen[int(I)] = (phi, m_)
        g_I = (L[:, I] - L[:, I - m_]) / m_
        for k in range(1, 5):
            m = (Ir == I) & (kr == k)
            if not m.any():
                continue
            E = Eall[(phi, m_, k)][:, :max(I - k + 1, 0)]
            pooled = E.ravel()
            pooled = pooled[np.isfinite(pooled)]
            qj = emp_q([E[j] for j in range(J)], pooled)
            point = L[:, I] + Ak[(phi, k)] * g_I
            Q_dt[m] = point[jr[m]][:, None] + qj[jr[m]]
    Q_dt = np.expm1(Q_dt)
    dt_params = pd.DataFrame([{'origin_last_obs': str(dates[I].date()), 'phi': p_, 'm': mm} for I, (p_, mm) in chosen.items()])
    print('damped trend done', round(time.time() - t00), 's', flush=True)

    # ============================================================ baseline from the scoring table + all models
    tab = load_scoring(None)
    base_rows = tab[tab.model == 'FluSight-baseline'][['reference_date', 'location', 'horizon'] + QC]
    mm = e[['reference_date', 'location', 'horizon']].merge(base_rows, on=['reference_date', 'location', 'horizon'], how='left')
    Q_bl = mm[QC].to_numpy(float)
    has_bl = np.isfinite(Q_bl).all(1)
    print('baseline rows matched', int(has_bl.sum()), 'of', n, flush=True)

    keep = has_bl & np.isfinite(Q_rw).all(1) & np.isfinite(Q_dt).all(1)
    print('common rows', int(keep.sum()), flush=True)


    def rescale(Q, lam):
        """Multiply the log1p distances of all quantiles from the median by lam (scalar or per-row array)."""
        Lq = np.log1p(Q)
        c = Lq[:, 11:12]
        return np.expm1(c + np.asarray(lam).reshape(-1, 1) * (Lq - c)) if np.ndim(lam) else np.expm1(c + lam * (Lq - c))


    def logwidth(Q):
        return np.log1p(Q[:, 21]) - np.log1p(Q[:, 1])


    # width-matched nulls: per-horizon lambda so that the mean 95% log-width equals the ensemble's (same information set,
    # ensemble-like sharpness).  lambda is chosen on a fixed grid; it is a diagnostic of the selection tilt, not a method.
    hz = e.horizon.to_numpy(int)
    LAM_GRID = np.round(np.arange(0.20, 1.801, 0.01), 2)
    target_w = {h: logwidth(Q0)[keep & (hz == h)].mean() for h in range(4)}
    lam_star = {}
    for nm, Qn in [('RW-log', Q_rw), ('Damped-trend', Q_dt)]:
        lam_star[nm] = {}
        for h in range(4):
            m_ = keep & (hz == h)
            diffs = [abs(logwidth(rescale(Qn[m_], l_)).mean() - target_w[h]) for l_ in LAM_GRID]
            lam_star[nm][h] = float(LAM_GRID[int(np.argmin(diffs))])
    lam_row = {nm: np.array([lam_star[nm][h] for h in hz]) for nm in lam_star}
    Q_rw_m = rescale(Q_rw, lam_row['RW-log'])
    Q_dt_m = rescale(Q_dt, lam_row['Damped-trend'])
    print('width-matching lambdas', lam_star, flush=True)
    FORE = {'FluSight-ensemble': Q0, 'FluSight-baseline': Q_bl, 'RW-log (causal)': Q_rw, 'Damped-trend (causal)': Q_dt,
            'RW-log (width-matched to ensemble)': Q_rw_m, 'Damped-trend (width-matched to ensemble)': Q_dt_m}
    ek = e[keep].reset_index(drop=True)
    bootk = Boot(ek)
    yk = y[keep]
    phk = ph[keep]
    seasonk = season[keep]
    SC = {nm: score_rows(Q[keep], yk) for nm, Q in FORE.items()}

    return SimpleNamespace(
        t00=t00, e=e, n=n, Q0=Q0, last=last,
        kr=kr, dt_params=dt_params, tab=tab, keep=keep, Q_rw=Q_rw,
        Q_dt=Q_dt, lam_star=lam_star, target_w=target_w, FORE=FORE, ek=ek,
        bootk=bootk, yk=yk, phk=phk, seasonk=seasonk, SC=SC,
        logwidth=logwidth, rescale=rescale,
    )


def coverage_table(FORE, keep, SC, bootk, ek, phk, seasonk):
    # ============================================================ coverage by phase with CIs
    WD = {nm: np.diff(scored_quantiles(Q[keep])[:, [1, 21]], axis=1).ravel() for nm, Q in FORE.items()}
    cov_rows = []
    for nm, r in SC.items():
        for scope, msk in [('all', np.ones(keep.sum(), bool))] + [(f'phase:{p}', phk == p) for p in PHASES] + \
                          [('phase:not_turn_peak', phk != 'turn_peak')] + [(f'turn_peak:{SEASON_LABEL[s]}', (phk == 'turn_peak') & (seasonk == s)) for s in SEASONS] + \
                          [(f'turn_peak:h{h}', (phk == 'turn_peak') & (ek.horizon.to_numpy() == h)) for h in range(4)]:
            c = bootk.ratio('week', r['cov'], mask=msk)
            a = bootk.ratio('week', r['above'], mask=msk)
            b_ = bootk.ratio('week', r['below'], mask=msk)
            w = bootk.ratio('week', r['wis'], mask=msk)
            wd = bootk.ratio('week', WD[nm], mask=msk)
            cov_rows.append(dict(forecaster=nm, scope=scope, n=int(msk.sum()), cov95=c['est'], cov95_lo=c['lo'], cov95_hi=c['hi'],
                                 above=a['est'], below=b_['est'], wis=w['est'], wis_lo=w['lo'], wis_hi=w['hi'],
                                 width95=wd['est'], width95_lo=wd['lo'], width95_hi=wd['hi']))
    CV = pd.DataFrame(cov_rows)
    return CV


if __name__ == '__main__':
    panel = build_panel()
    t00, e, n, Q0 = panel.t00, panel.e, panel.n, panel.Q0
    last, kr, dt_params, tab = panel.last, panel.kr, panel.dt_params, panel.tab
    keep, Q_rw, Q_dt, lam_star = panel.keep, panel.Q_rw, panel.Q_dt, panel.lam_star
    target_w, FORE, ek, bootk = panel.target_w, panel.FORE, panel.ek, panel.bootk
    yk, phk, seasonk, SC = panel.yk, panel.phk, panel.seasonk, panel.SC
    logwidth, rescale = panel.logwidth, panel.rescale

    dt_params.to_csv(RES / 'exp4_damped_trend_params.csv', index=False)
    # lambda curve: coverage by phase, tilt and WIS as the interval width of each causal null is scaled (single lambda for all horizons)
    curve = []
    for nm, Qn in [('RW-log', Q_rw), ('Damped-trend', Q_dt)]:
        for l_ in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6]:
            Qs = rescale(Qn[keep], l_)
            r_ = score_rows(Qs, yk)
            curve.append(dict(null=nm, lam=l_, mean_log_width95=float(logwidth(Qs).mean()), cov_all=float(r_['cov'].mean()),
                              cov_stable=float(r_['cov'][phk == 'stable'].mean()), cov_prepeak=float(r_['cov'][phk == 'turn_peak'].mean()),
                              cov_post_peak=float(r_['cov'][phk == 'post_peak'].mean()),
                              tilt_stable_minus_prepeak=float(r_['cov'][phk == 'stable'].mean() - r_['cov'][phk == 'turn_peak'].mean()), wis=float(r_['wis'].mean())))
    curve.append(dict(null='FluSight-ensemble (reference)', lam=1.0, mean_log_width95=float(logwidth(Q0[keep]).mean()), cov_all=float(SC['FluSight-ensemble']['cov'].mean()),
                      cov_stable=float(SC['FluSight-ensemble']['cov'][phk == 'stable'].mean()), cov_prepeak=float(SC['FluSight-ensemble']['cov'][phk == 'turn_peak'].mean()),
                      cov_post_peak=float(SC['FluSight-ensemble']['cov'][phk == 'post_peak'].mean()),
                      tilt_stable_minus_prepeak=float(SC['FluSight-ensemble']['cov'][phk == 'stable'].mean() - SC['FluSight-ensemble']['cov'][phk == 'turn_peak'].mean()),
                      wis=float(SC['FluSight-ensemble']['wis'].mean())))
    pd.DataFrame(curve).to_csv(RES / 'exp4_lambda_curve.csv', index=False)
    n_cov_check = {'ensemble_stable_covered_count': int(SC['FluSight-ensemble']['cov'][phk == 'stable'].sum()),
                   'rw_log_stable_covered_count': int(SC['RW-log (causal)']['cov'][phk == 'stable'].sum())}

    CV = coverage_table(FORE, keep, SC, bootk, ek, phk, seasonk)
    CV.to_csv(RES / 'exp4_coverage_by_phase.csv', index=False)

    # selection tilt: coverage among all rows (and among stable rows) minus coverage among pre-peak rows
    tilt_rows = []
    dr = {}
    for nm, r in SC.items():
        pk = phk == 'turn_peak'
        for ref_name, refm in [('all_non_prepeak_rows', ~pk), ('stable_rows', phk == 'stable'), ('all_rows', np.ones(len(pk), bool))]:
            d_ = bootk.draws_ratio('week', r['cov'], mask=refm) - bootk.draws_ratio('week', r['cov'], mask=pk)
            pt = r['cov'][refm].mean() - r['cov'][pk].mean()
            tilt_rows.append(dict(forecaster=nm, reference=ref_name, tilt=float(pt), lo=float(np.quantile(d_, .025)), hi=float(np.quantile(d_, .975)),
                                  cov_reference=float(r['cov'][refm].mean()), cov_prepeak=float(r['cov'][pk].mean()),
                                  deficit_vs_095_prepeak=float(0.95 - r['cov'][pk].mean())))
            dr[(nm, ref_name)] = d_
    TL = pd.DataFrame(tilt_rows)
    # ratio of each null's tilt to the ensemble tilt
    ratio_rows = []
    for ref_name in ['all_non_prepeak_rows', 'stable_rows', 'all_rows']:
        te = TL[(TL.forecaster == 'FluSight-ensemble') & (TL.reference == ref_name)].tilt.iloc[0]
        for nm in FORE:
            if nm == 'FluSight-ensemble':
                continue
            tn = TL[(TL.forecaster == nm) & (TL.reference == ref_name)].tilt.iloc[0]
            d_ = dr[(nm, ref_name)] / dr[('FluSight-ensemble', ref_name)]
            ratio_rows.append(dict(null=nm, reference=ref_name, null_tilt=float(tn), ensemble_tilt=float(te), ratio_null_to_ensemble=float(tn / te),
                                   lo=float(np.nanquantile(d_, .025)), hi=float(np.nanquantile(d_, .975))))
    TL.to_csv(RES / 'exp4_selection_tilt.csv', index=False)
    pd.DataFrame(ratio_rows).to_csv(RES / 'exp4_selection_tilt_ratio.csv', index=False)
    print('coverage/tilt done', round(time.time() - t00), 's', flush=True)

    # ============================================================ oracle null (authors' simulation, unchanged)
    oracle = None
    try:
        import robustness_extra as rx
        rev = pd.read_pickle(P('out/rev.pkl'))
        er = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)].copy()
        truth = pd.read_csv(rx.TRUTH)
        truth['location'] = truth['location'].astype(str)
        oracle = rx.calibrated_peak_null(er, truth)
        oracle['note'] = "authors' calibrated_peak_null re-run unchanged (n_sim=100, seed=20261214); centred on the true smoothed trajectory = oracle forecaster"
    except Exception as ex:  # keep the rest of the experiment if the legacy function fails
        oracle = {'error': repr(ex)}
    print('oracle', oracle, round(time.time() - t00), 's', flush=True)

    # ============================================================ origin-observable stratification
    yl_last = last[keep]
    med_log = np.log1p(Q0[keep][:, 11])
    impl = {nm: (np.log1p(Q[keep][:, 11]) - yl_last) / kr[keep] for nm, Q in FORE.items()}
    CUTS = [-np.inf, -0.15, -0.05, 0.05, 0.15, np.inf]
    LABS = ['<=-0.15', '(-0.15,-0.05]', '(-0.05,0.05]', '(0.05,0.15]', '>0.15']


    def binned(x):
        b = pd.cut(pd.Series(x), CUTS, labels=LABS).astype(object)
        b[~np.isfinite(x)] = 'NA'
        return b.to_numpy()


    strata_vars = {'hospital_growth_g0': binned(ek.g0.to_numpy(float)), 'ED_growth_ged0': binned(ek.ged0.to_numpy(float)),
                   'forecast_implied_growth_per_week(ensemble)': binned(impl['FluSight-ensemble'])}
    st_rows = []
    for vname, bins in strata_vars.items():
        for nm, r in SC.items():
            bb = bins if vname != 'forecast_implied_growth_per_week(ensemble)' else bins
            if vname.startswith('forecast_implied'):
                bb = binned(impl[nm])                       # each forecaster's own implied growth
            for lab in LABS + ['NA']:
                m = bb == lab
                if m.sum() == 0:
                    continue
                pk = m & (phk == 'turn_peak')
                npk = m & (phk != 'turn_peak')
                c_all = bootk.ratio('week', r['cov'], mask=m)
                c_pk = r['cov'][pk].mean() if pk.sum() else np.nan
                st_rows.append(dict(variable=vname, forecaster=nm, bin=lab, n=int(m.sum()), share_of_rows=float(m.mean()),
                                    n_prepeak=int(pk.sum()), share_prepeak_in_bin=float(pk.sum() / m.sum()),
                                    cov95_all_rows=c_all['est'], cov95_all_lo=c_all['lo'], cov95_all_hi=c_all['hi'],
                                    deficit_all_rows=0.95 - c_all['est'], cov95_prepeak=float(c_pk), cov95_non_prepeak=float(r['cov'][npk].mean()) if npk.sum() else np.nan,
                                    above_all_rows=float(r['above'][m].mean()), wis_all_rows=float(r['wis'][m].mean())))
    pd.DataFrame(st_rows).to_csv(RES / 'exp4_origin_observable_strata.csv', index=False)

    # What share of the pre-peak deficit can be anticipated at the origin? coverage of the ensemble among rows that are
    # (a) all rows with ED growth above a cut, (b) the pre-peak rows only
    ant = []
    for nm in list(FORE):
        r = SC[nm]
        for cut in [0.0, 0.15, 0.30]:
            m = np.isfinite(ek.ged0.to_numpy(float)) & (ek.ged0.to_numpy(float) > cut)
            for lab, msk in [('ED growth > %.2f (all rows)' % cut, m)]:
                c = bootk.ratio('week', r['cov'], mask=msk)
                ant.append(dict(forecaster=nm, rule=lab, n=int(msk.sum()), share_prepeak=float((msk & (phk == 'turn_peak')).sum() / msk.sum()),
                                cov95=c['est'], cov95_lo=c['lo'], cov95_hi=c['hi'], above=float(r['above'][msk].mean())))
    pd.DataFrame(ant).to_csv(RES / 'exp4_ed_growth_threshold_coverage.csv', index=False)

    # ============================================================ position of the ensemble among all models (pre-peak coverage)
    tt = tab[(tab.season.isin(SEASONS))]
    pm_rows = []
    for m_, g in tt.groupby('model'):
        pk = g.ph4 == 'turn_peak'
        if pk.sum() < 200:
            continue
        pm_rows.append(dict(model=m_, n_turn_peak=int(pk.sum()), cov95_prepeak=float(g.cov95_0[pk].mean()), cov95_stable=float(g.cov95_0[g.ph4 == 'stable'].mean()),
                            cov95_all=float(g.cov95_0.mean()), tilt_stable_minus_prepeak=float(g.cov95_0[g.ph4 == 'stable'].mean() - g.cov95_0[pk].mean())))
    PM = pd.DataFrame(pm_rows).sort_values('cov95_prepeak')
    PM.to_csv(RES / 'exp4_all_models_prepeak_coverage.csv', index=False)

    summary = {'meta': run_meta(), 'width_matching_lambda_by_horizon': lam_star, 'stable_count_check': n_cov_check, 'mean_log_width95_by_horizon_ensemble': target_w, 'n_common_rows': int(keep.sum()), 'n_rows_ensemble': n, 'oracle_null_authors': oracle,
               'prepeak_cov95': {nm: float(SC[nm]['cov'][phk == 'turn_peak'].mean()) for nm in SC},
               'stable_cov95': {nm: float(SC[nm]['cov'][phk == 'stable'].mean()) for nm in SC},
               'tilt_stable_minus_prepeak': {nm: float(SC[nm]['cov'][phk == 'stable'].mean() - SC[nm]['cov'][phk == 'turn_peak'].mean()) for nm in SC},
               'models_71_prepeak_cov_quantiles_min_q25_med_q75_max': [float(x) for x in np.quantile(PM.cov95_prepeak, [0, .25, .5, .75, 1])],
               'n_models_prepeak_cov': int(len(PM)),
               'ensemble_rank_prepeak_cov_among_models(1=lowest)': int((PM.cov95_prepeak < PM[PM.model == 'FluSight-ensemble'].cov95_prepeak.iloc[0]).sum() + 1),
               'damped_trend_chosen_params_value_counts': dt_params.groupby(['phi', 'm']).size().reset_index(name='n').to_dict('records')}
    save_json(summary, 'exp4_summary.json')
    print('exp4 done', round(time.time() - t00), 's')
