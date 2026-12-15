"""Experiment 5 (M5): published-method baselines against the focal rule, same data, same inference.

1. Gibbs-Candes adaptive conformal inference (ACI), standard form: a miscoverage level alpha_t is updated online,
       alpha_{t+1} = alpha_t + gamma * (alpha - err_t),      err_t = 1{y_t outside the interval issued with alpha_t},
   and the interval issued at t is the (alpha_t/2, 1 - alpha_t/2) quantile interval of the model's own predictive distribution
   (23 quantiles, linear interpolation of log1p(q) in the level, linear tail extrapolation, levels clipped to [0.001, 0.999]).
   It is applied to every central interval of the WIS (11 levels alpha = 0.02, 0.05, 0.1, ..., 0.9; median unchanged), or in the
   one-sided (asymmetric) form where each of the 23 quantile levels tau has its own level state
       tau_{t+1} = tau_t + gamma * (tau - 1{y_t <= issued quantile}).
   Four variants: {symmetric, asymmetric} x {state per jurisdiction-horizon series, state pooled over jurisdictions per horizon
   (batch update with the mean error of an origin)}. Feedback is delayed exactly as for the paper's trackers: an outcome enters
   the state only when its target week is >= 7 days old at the forecast origin.
   gamma grid (pre-declared): {0.005, 0.01, 0.02, 0.05, 0.10}; nested leave-one-season-out choice of gamma.
2. Covariate recalibration, expanding window, causal: training rows at origin t are all ensemble forecasts (all jurisdictions and
   horizons) whose target week is before t, with covariates as they were known at THEIR origin.
     OLS  : r = log1p(y) - log1p(median) ~ 1 + b56 [+ ED growth g_ED0 (+ NA flag)] [+ hospital growth g0 (+ NA flag)]; the fitted
            r_hat shifts all quantiles (symmetric) or the upper half with the ramp w(tau) (upper), r_hat clipped to [-1.5, 1.5].
     QR   : for each of the 23 levels, linear quantile regression of log1p(y) - log1p(q_tau) on the same covariates; the fitted
            conditional quantile of that exceedance is added to log1p(q_tau).
   Minimum 300 training rows (otherwise the forecast is unchanged); QR is solved with a smoothed check loss (log-sum-exp, s = 0.02,
   L-BFGS) and verified against sklearn's exact LP solver on sampled fits.
"""
import time

from scipy.optimize import minimize
from sklearn.linear_model import QuantileRegressor

from revlib import *  # noqa: F401,F403

t00 = time.time()
e = ensemble_panel()
n = len(e)
Q0 = e[QC].to_numpy(float)
y = e.y.to_numpy(float)
season = e.season.to_numpy()
ph = e.ph4.to_numpy()
pop = e.pop100k.to_numpy(float)
base = score_rows(Q0, y)
L0 = np.log1p(Q0)
yl = np.log1p(y)

GAMMAS = [0.005, 0.01, 0.02, 0.05, 0.10]
MODES = ['sym_series', 'asym_series', 'sym_pooled', 'asym_pooled']
decl = {'gamma_grid': GAMMAS, 'aci_variants': MODES, 'level_clip': [0.001, 0.999], 'min_training_rows_regression': 300,
        'regression_feature_sets': ['b56', 'b56+ED', 'b56+hosp', 'b56+ED+hosp'], 'qr_smoothing_s': 0.02}

# ================================================================================ ACI
order = np.lexsort((e.horizon.to_numpy(), e.location.to_numpy(), e.reference_date.to_numpy()))     # by origin, then jurisdiction, horizon
inv = np.empty(n, int)
inv[order] = np.arange(n)
ref_s = e.reference_date.to_numpy()[order]
tgt_s = e.target_end_date.to_numpy()[order]
loc_s = e.location.to_numpy()[order]
h_s = e.horizon.to_numpy(int)[order]
y_s = y[order]
L_s = L0[order]
Q_s = Q0[order]
slo = (L_s[:, 1] - L_s[:, 0]) / (LEV[1] - LEV[0])
shi = (L_s[:, 22] - L_s[:, 21]) / (LEV[22] - LEV[21])
PMIN, PMAX = 0.001, 0.999
A_TARGET = 2 * LEV[:11]


def qfun(l, p, s_lo, s_hi):
    v = np.interp(p, LEV, l)
    lo = p < LEV[0]
    hi = p > LEV[-1]
    if lo.any():
        v[lo] = l[0] + (p[lo] - LEV[0]) * s_lo
    if hi.any():
        v[hi] = l[-1] + (p[hi] - LEV[-1]) * s_hi
    return np.maximum(v, 0.0)


def issue(i, state, sym):
    """Quantile forecast (23,) and error vector for row i given the level state."""
    l = L_s[i]
    if sym:
        p_lo = np.clip(state / 2, PMIN, 0.5)
        ql = qfun(l, p_lo, slo[i], shi[i])
        qh = qfun(l, 1 - p_lo, slo[i], shi[i])
        out = np.empty(23)
        out[:11] = ql
        out[22:11:-1] = qh
        out[11] = l[11]
        yy = np.log1p(y_s[i])
        err = ((yy < ql) | (yy > qh)).astype(float)
        return np.expm1(out), err
    p = np.clip(state, PMIN, PMAX)
    q = qfun(l, p, slo[i], shi[i])
    err = (np.log1p(y_s[i]) <= q).astype(float)
    return np.expm1(q), err


def aci_run(mode, gamma):
    sym = mode.startswith('sym')
    pooled = mode.endswith('pooled')
    tgt_lv = A_TARGET if sym else LEV
    out = np.empty((n, 23))
    day = np.timedelta64(7, 'D')
    state = {}
    pending = {}
    if not pooled:
        for i in range(n):
            t = ref_s[i]
            key = (loc_s[i], h_s[i])
            st = state.setdefault(key, tgt_lv.copy())
            lst = pending.get(key)
            if lst:
                j = 0
                while j < len(lst) and lst[j][0] <= t:
                    st += gamma * (tgt_lv - lst[j][1])
                    j += 1
                if j:
                    del lst[:j]
            q, err = issue(i, st, sym)
            out[i] = q
            pending.setdefault(key, []).append((tgt_s[i] + day, err))
    else:
        dates = np.unique(ref_s)
        bounds = np.searchsorted(ref_s, dates)
        bounds = np.r_[bounds, n]
        for di, t in enumerate(dates):
            for hh, lst in pending.items():
                j = 0
                st = state.setdefault(hh, tgt_lv.copy())
                while j < len(lst) and lst[j][0] <= t:
                    st += gamma * (tgt_lv - lst[j][1])
                    j += 1
                if j:
                    del lst[:j]
            errs = {}
            for i in range(bounds[di], bounds[di + 1]):
                hh = h_s[i]
                st = state.setdefault(hh, tgt_lv.copy())
                q, err = issue(i, st, sym)
                out[i] = q
                errs.setdefault(hh, []).append(err)
            for hh, lst_e in errs.items():
                pending.setdefault(hh, []).append((t + day * (hh + 1), np.mean(lst_e, axis=0)))
    return out[inv]


ARMS = {}      # name -> Q matrix in panel order
FAM = {}
TRIG = {}
Qf, on_f = apply_spec(e, Q0, **TABLE12['ed_accel_upper'])
ARMS['focal_ED-accel_upper'] = Qf
FAM['focal_ED-accel_upper'] = 'focal'
TRIG['focal_ED-accel_upper'] = float(on_f.mean())
Qh, on_h = apply_spec(e, Q0, **TABLE12['hosp_accel_upper'])
ARMS['hosp-accel_upper'] = Qh
FAM['hosp-accel_upper'] = 'focal_variant'
TRIG['hosp-accel_upper'] = float(on_h.mean())
for mode in MODES:
    for g in GAMMAS:
        ARMS[f'aci_{mode}_g{g}'] = aci_run(mode, g)
        FAM[f'aci_{mode}_g{g}'] = 'ACI'
        print('ACI', mode, g, round(time.time() - t00), 's', flush=True)

# ================================================================================ regression recalibration
ref_d = e.reference_date.to_numpy()
tgt_d = e.target_end_date.to_numpy()
b56 = e.b56.to_numpy(float)
ged0 = e.ged0.to_numpy(float)
g0 = e.g0.to_numpy(float)
FEATS = {
    'b56': [np.ones(n), b56],
    'b56+ED': [np.ones(n), b56, np.nan_to_num(ged0), np.isnan(ged0).astype(float)],
    'b56+hosp': [np.ones(n), b56, np.nan_to_num(g0), np.isnan(g0).astype(float)],
    'b56+ED+hosp': [np.ones(n), b56, np.nan_to_num(ged0), np.isnan(ged0).astype(float), np.nan_to_num(g0), np.isnan(g0).astype(float)],
}
FEATS = {k: np.column_stack(v) for k, v in FEATS.items()}
MIN_TRAIN = 300
S_SMOOTH = 0.02
origins = np.unique(ref_d)
R = yl - L0[:, 11]                          # median log residual
EXC = yl[:, None] - L0                      # exceedance of the outcome over every log quantile


def fit_qr(X, z, tau, b0):
    def f(b):
        u = z - X @ b
        zz = u / S_SMOOTH
        a = tau * zz
        c = (tau - 1) * zz
        m = np.maximum(a, c)
        rho = S_SMOOTH * (m + np.log(np.exp(a - m) + np.exp(c - m)))
        g = 1 / (1 + np.exp(-zz)) - (1 - tau)
        return rho.mean(), -(X.T @ g) / len(z)
    res = minimize(f, b0, jac=True, method='L-BFGS-B', options={'maxiter': 200, 'gtol': 1e-9})
    return res.x


qr_checks = []
check_origins = set(origins[[30, 55, 80]])
for fs, X in FEATS.items():
    p = X.shape[1]
    r_hat = np.zeros(n)
    delta = np.zeros((n, 23))
    beta_prev = np.zeros((23, p))
    for d in origins:
        tr = tgt_d < d
        te = ref_d == d
        if tr.sum() < MIN_TRAIN:
            continue
        Xtr = X[tr]
        bo, *_ = np.linalg.lstsq(Xtr, R[tr], rcond=None)
        r_hat[te] = X[te] @ bo
        if fs in ('b56', 'b56+ED', 'b56+hosp', 'b56+ED+hosp'):
            for k in range(23):
                b = fit_qr(Xtr, EXC[tr, k], LEV[k], beta_prev[k])
                beta_prev[k] = b
                delta[te, k] = X[te] @ b
            if fs == 'b56+ED' and d in check_origins:
                k = 21
                ex = QuantileRegressor(quantile=LEV[k], alpha=0.0, solver='highs').fit(Xtr[:, 1:], EXC[tr, k])
                bex = np.r_[ex.intercept_, ex.coef_]
                qr_checks.append({'origin': str(pd.Timestamp(d).date()), 'level': float(LEV[k]), 'n_train': int(tr.sum()),
                                  'beta_smooth': [float(v) for v in beta_prev[k]], 'beta_exact_lp': [float(v) for v in bex],
                                  'max_abs_coef_diff': float(np.abs(beta_prev[k] - bex).max())})
    rc = np.clip(r_hat, -1.5, 1.5)
    ARMS[f'ols_{fs}_sym'] = np.expm1(L0 + rc[:, None])
    ARMS[f'ols_{fs}_upper'] = np.expm1(L0 + np.maximum(rc, 0)[:, None] * W_UP[None, :])
    ARMS[f'qr_{fs}'] = np.expm1(L0 + np.clip(delta, -1.5, 1.5))
    for nm in (f'ols_{fs}_sym', f'ols_{fs}_upper', f'qr_{fs}'):
        FAM[nm] = 'OLS' if nm.startswith('ols') else 'QR'
    print('regression', fs, round(time.time() - t00), 's', flush=True)

# ================================================================================ scoring and nested gamma selection
S = {'original': base}
for nm, Q in ARMS.items():
    S[nm] = score_rows(Q, y)
boot = Boot(e)
nested = {}
for mode in MODES:
    sel = np.zeros(n)
    sel_cov = np.zeros(n)
    sel_l = np.zeros(n)
    sel_a = np.zeros(n)
    sel_b = np.zeros(n)
    folds = {}
    for sh in SEASONS:
        tr, te = season != sh, season == sh
        obj = {g: S[f'aci_{mode}_g{g}']['wis'][tr].mean() for g in GAMMAS}
        gs = min(obj, key=obj.get)
        ob_te = {g: S[f'aci_{mode}_g{g}']['wis'][te].mean() for g in GAMMAS}
        folds[SEASON_LABEL[sh]] = {'gamma_selected': gs, 'train_wis_by_gamma': obj, 'heldout_wis_by_gamma': ob_te,
                                   'heldout_best_in_hindsight_gamma': min(ob_te, key=ob_te.get)}
        r = S[f'aci_{mode}_g{gs}']
        sel[te] = r['wis'][te]
        sel_cov[te] = r['cov'][te]
        sel_l[te] = r['lwis'][te]
        sel_a[te] = r['above'][te]
        sel_b[te] = r['below'][te]
    nm = f'aci_{mode}_nested'
    S[nm] = {'wis': sel, 'cov': sel_cov, 'lwis': sel_l, 'above': sel_a, 'below': sel_b}
    FAM[nm] = 'ACI_nested'
    nested[mode] = folds
save_json({'declaration': decl, 'nested_gamma': nested, 'qr_exact_check': qr_checks}, 'exp5_declaration_and_checks.json')

scopes = std_scopes(e)
SCH = ['week', 'mbb4', 'mbb8']
rows = []
vs_focal = []
foc = S['focal_ED-accel_upper']
for nm, r in S.items():
    if nm == 'original':
        continue
    rows += collect_stats(boot, nm, r, base, pop, scopes, SCH, legacy=True, extra={'family': FAM.get(nm, '')})
    if nm != 'focal_ED-accel_upper':
        dwf = r['wis'] - foc['wis']
        for sc_name, msk in scopes.items():
            for sch in SCH:
                res = boot.ratio(sch, dwf, mask=msk)
                vs_focal.append(dict(arm=nm, family=FAM.get(nm, ''), scope=sc_name, scheme=sch, n=int(msk.sum()), **res))
st = pd.DataFrame(rows)
st.to_csv(RES / 'exp5_arm_stats.csv', index=False)
pd.DataFrame(vs_focal).to_csv(RES / 'exp5_arm_minus_focal.csv', index=False)

pm = []
for nm, r in S.items():
    for p_ in PHASES + ['all']:
        m = np.ones(n, bool) if p_ == 'all' else ph == p_
        pm.append(dict(arm=nm, family=FAM.get(nm, 'original'), phase=p_, n=int(m.sum()), wis=float(r['wis'][m].mean()), cov95=float(r['cov'][m].mean()),
                       above=float(r['above'][m].mean()), below=float(r['below'][m].mean())))
pd.DataFrame(pm).to_csv(RES / 'exp5_phase_means.csv', index=False)
rs = pd.DataFrame({'reference_date': e.reference_date.to_numpy(), 'location': e.location.to_numpy(), 'horizon': e.horizon.to_numpy(), 'season': season, 'ph4': ph})
rs = pd.concat([rs, pd.DataFrame({f'wis__{k}': v['wis'] for k, v in S.items()})], axis=1)
rs.to_parquet(RES / 'exp5_rowscores_ensemble.parquet', compression='zstd', index=False)


def pick(arm, scope='all', metric='d_wis', sch='week'):
    q = st[(st.arm == arm) & (st.scope == scope) & (st.metric == metric) & (st.scheme == sch)].iloc[0]
    return {k: float(q[k]) for k in ('est', 'lo', 'hi')}


best_aci = min([a for a in S if a.startswith('aci_') and not a.endswith('nested')], key=lambda a: S[a]['wis'].mean())
summary = {'meta': run_meta(), 'focal_all_week': pick('focal_ED-accel_upper'), 'best_aci_in_sample': best_aci,
           'best_aci_all_week': pick(best_aci), 'trigger_rates': TRIG,
           'all_arms_pooled_delta_week': {a: pick(a)['est'] for a in S if a != 'original'}, 'qr_exact_check': qr_checks}
save_json(summary, 'exp5_summary.json')
print('exp5 done', round(time.time() - t00), 's')
