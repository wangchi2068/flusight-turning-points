"""v2 Experiments 1 & 2: Main PSRA results, 5-phase decomposition, per-season, and same-panel baselines.

Runs on the 17,674 subnational FluSight-ensemble rows (2023-24 to 2025-26) using circular
ISO week distance and the unified `apply_floor_log` operator. All baselines are scored on the
exact same rows with the exact same `Boot(e, B=5000)` common-random-number draws.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
STUDY_MINI = Path(r'D:\codeg_work\论文相关\1215\output\flusight-review\work_new\mini')
if 'FLUSIGHT_STUDY' not in os.environ and STUDY_MINI.exists():
    os.environ['FLUSIGHT_STUDY'] = str(STUDY_MINI)

sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'v2'))

import revlib as r  # noqa: E402
from revlib import LEV, Boot  # noqa: E402
import psra_core as pc  # noqa: E402


def _eval_arm(e: pd.DataFrame, boot: Boot, s0: dict, Q0: np.ndarray, y: np.ndarray, Q: np.ndarray, label: str, family: str) -> dict:
    s = r.score_rows(Q, y)
    dl = s['lwis'] - s0['lwis']
    dc = s['wis'] - s0['wis']
    pre = (e['ph4'] == 'turn_peak').to_numpy()
    post = (e['ph4'] == 'post_peak').to_numpy()
    stab = (e['ph4'] == 'stable').to_numpy()

    wl = boot.ratio('week', dl)
    wc = boot.ratio('week', dc)
    m4l = boot.ratio('mbb4', dl)
    m8l = boot.ratio('mbb8', dl)
    m4c = boot.ratio('mbb4', dc)
    m8c = boot.ratio('mbb8', dc)

    pre_l = boot.ratio('week', dl, mask=pre)
    post_l = boot.ratio('week', dl, mask=post)
    pre_c = boot.ratio('week', dc, mask=pre)
    post_c = boot.ratio('week', dc, mask=post)

    # Top-5 reference weeks contribution share
    df_wk = e[['season', 'ref_key']].copy()
    df_wk['dl'] = dl
    df_wk['dc'] = dc
    wk_sum = df_wk.groupby(['season', 'ref_key'])[['dl', 'dc']].sum()
    top5_log = float(wk_sum['dl'].sort_values().head(5).sum() / dl.sum()) if abs(dl.sum()) > 1e-12 else 0.0
    top5_cnt = float(wk_sum['dc'].sort_values().head(5).sum() / dc.sum()) if abs(dc.sum()) > 1e-12 else 0.0

    # Width diagnostics (sharpness)
    L0 = np.log1p(np.maximum(Q0, 0.0))
    L1 = np.log1p(np.maximum(Q, 0.0))
    w_log0 = L0[:, 21] - L0[:, 1]
    w_log1 = L1[:, 21] - L1[:, 1]
    w_cnt0 = Q0[:, 21] - Q0[:, 1]
    w_cnt1 = Q[:, 21] - Q[:, 1]

    out = {
        'arm': label,
        'family': family,
        'n': int(len(e)),
        'log_est': float(dl.mean()),
        'log_rel_pct': float(100.0 * dl.mean() / s0['lwis'].mean()),
        'log_lo': float(wl['lo']),
        'log_hi': float(wl['hi']),
        'log_p': float(wl['p_ge0']),
        'log_mbb4_lo': float(m4l['lo']),
        'log_mbb4_hi': float(m4l['hi']),
        'log_mbb8_lo': float(m8l['lo']),
        'log_mbb8_hi': float(m8l['hi']),
        'cnt_est': float(dc.mean()),
        'cnt_rel_pct': float(100.0 * dc.mean() / s0['wis'].mean()),
        'cnt_lo': float(wc['lo']),
        'cnt_hi': float(wc['hi']),
        'cnt_p': float(wc['p_ge0']),
        'cnt_mbb4_lo': float(m4c['lo']),
        'cnt_mbb4_hi': float(m4c['hi']),
        'cnt_mbb8_lo': float(m8c['lo']),
        'cnt_mbb8_hi': float(m8c['hi']),
        'pre_log': float(pre_l['est']),
        'pre_log_lo': float(pre_l['lo']),
        'pre_log_hi': float(pre_l['hi']),
        'post_log': float(post_l['est']),
        'post_log_lo': float(post_l['lo']),
        'post_log_hi': float(post_l['hi']),
        'stab_log': float(dl[stab].mean()),
        'pre_cnt': float(pre_c['est']),
        'post_cnt': float(post_c['est']),
        'stab_cnt': float(dc[stab].mean()),
        'cov_pre': float(s['cov'][pre].mean()),
        'cov_post': float(s['cov'][post].mean()),
        'cov_all': float(s['cov'].mean()),
        'top5_log_share': top5_log,
        'top5_cnt_share': top5_cnt,
        'max_log_width_diff': float(np.abs(w_log1 - w_log0).max()),
        'cnt_width_all_orig': float(w_cnt0.mean()),
        'cnt_width_all_new': float(w_cnt1.mean()),
        'cnt_width_pre_orig': float(w_cnt0[pre].mean()),
        'cnt_width_pre_new': float(w_cnt1[pre].mean()),
        'cnt_width_pre_pct': float(100.0 * (w_cnt1[pre].mean() / w_cnt0[pre].mean() - 1.0)),
    }
    for ss in (2023, 2024, 2025):
        sm = (e['season'] == ss).to_numpy()
        sl = boot.ratio('week', dl, mask=sm)
        sc = boot.ratio('week', dc, mask=sm)
        out[f's{ss}_log'] = float(sl['est'])
        out[f's{ss}_log_lo'] = float(sl['lo'])
        out[f's{ss}_log_hi'] = float(sl['hi'])
        out[f's{ss}_cnt'] = float(sc['est'])
        out[f's{ss}_cnt_lo'] = float(sc['lo'])
        out[f's{ss}_cnt_hi'] = float(sc['hi'])
    return out


def _run_ols_and_qr(e: pd.DataFrame, Q0: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Recompute causal expanding OLS (b56+ED, upper & sym) and QR (b56+ED) on `e` (matching exp5_baselines.py)."""
    n = len(e)
    L0 = np.log1p(Q0)
    yl = np.log1p(y)
    ref_d = e['reference_date'].to_numpy()
    tgt_d = e['target_end_date'].to_numpy()
    b56 = e['b56'].to_numpy(float)
    ged0 = e['ged0'].to_numpy(float)
    X = np.column_stack([np.ones(n), b56, np.nan_to_num(ged0), np.isnan(ged0).astype(float)])
    origins = np.unique(ref_d)
    R = yl - L0[:, 11]
    EXC = yl[:, None] - L0
    S_SMOOTH = 0.02
    MIN_TRAIN = 300

    def fit_qr(Xtr, z, tau, b0):
        def f(b):
            u = z - Xtr @ b
            zz = u / S_SMOOTH
            a = tau * zz
            c = (tau - 1) * zz
            m = np.maximum(a, c)
            rho = S_SMOOTH * (m + np.log(np.exp(a - m) + np.exp(c - m)))
            g = 1.0 / (1.0 + np.exp(-zz)) - (1.0 - tau)
            return rho.mean(), -(Xtr.T @ g) / len(z)
        res = minimize(f, b0, jac=True, method='L-BFGS-B', options={'maxiter': 200, 'gtol': 1e-9})
        return res.x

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
        for k in range(23):
            b = fit_qr(Xtr, EXC[tr, k], LEV[k], beta_prev[k])
            beta_prev[k] = b
            delta[te, k] = X[te] @ b

    rc = np.clip(r_hat, -1.5, 1.5)
    return {
        'ols_b56+ED_upper': np.maximum.accumulate(np.clip(np.expm1(L0 + np.maximum(rc, 0.0)[:, None] * r.W_UP[None, :]), 0, 1e6), axis=1),
        'ols_b56+ED_sym': np.maximum.accumulate(np.clip(np.expm1(L0 + rc[:, None]), 0, 1e6), axis=1),
        'qr_b56+ED': np.maximum.accumulate(np.clip(np.expm1(L0 + np.clip(delta, -1.5, 1.5)), 0, 1e6), axis=1),
    }


def _run_aci_pooled(e: pd.DataFrame, Q0: np.ndarray, y: np.ndarray, sym: bool, gammas=(0.005, 0.01, 0.02, 0.05, 0.10)) -> np.ndarray:
    """Recompute nested LOSO pooled ACI (sym & asym) matching exp5_baselines.py."""
    n = len(e)
    order = np.lexsort((e['horizon'].to_numpy(), e['location'].to_numpy(), e['reference_date'].to_numpy()))
    inv = np.empty(n, int)
    inv[order] = np.arange(n)
    ref_s = e['reference_date'].to_numpy()[order]
    h_s = e['horizon'].to_numpy(int)[order]
    y_s = y[order]
    L_s = np.log1p(Q0[order])
    slo = (L_s[:, 1] - L_s[:, 0]) / (LEV[1] - LEV[0])
    shi = (L_s[:, 22] - L_s[:, 21]) / (LEV[22] - LEV[21])
    PMIN, PMAX = 0.001, 0.999
    A_TARGET = 2 * LEV[:11]
    tgt_lv = A_TARGET if sym else LEV
    day = np.timedelta64(7, 'D')
    dates = np.unique(ref_s)
    bounds = np.r_[np.searchsorted(ref_s, dates), n]

    def qfun(l, p, s_lo, s_hi):
        v = np.interp(p, LEV, l)
        lo = p < LEV[0]
        hi = p > LEV[-1]
        if lo.any():
            v[lo] = l[0] + (p[lo] - LEV[0]) * s_lo
        if hi.any():
            v[hi] = l[-1] + (p[hi] - LEV[-1]) * s_hi
        return np.maximum(v, 0.0)

    by_g = {}
    for g in gammas:
        out = np.empty((n, 23))
        state, pending = {}, {}
        for di, t in enumerate(dates):
            for hh, lst in pending.items():
                j = 0
                st = state.setdefault(hh, tgt_lv.copy())
                while j < len(lst) and lst[j][0] <= t:
                    st += g * (tgt_lv - lst[j][1])
                    j += 1
                if j:
                    del lst[:j]
            errs = {}
            for i in range(bounds[di], bounds[di + 1]):
                hh = h_s[i]
                st = state.setdefault(hh, tgt_lv.copy())
                l = L_s[i]
                if sym:
                    p_lo = np.clip(st / 2, PMIN, 0.5)
                    ql = qfun(l, p_lo, slo[i], shi[i])
                    qh = qfun(l, 1 - p_lo, slo[i], shi[i])
                    qrow = np.empty(23)
                    qrow[:11] = ql
                    qrow[22:11:-1] = qh
                    qrow[11] = l[11]
                    yy = np.log1p(y_s[i])
                    err = ((yy < ql) | (yy > qh)).astype(float)
                    out[i] = np.expm1(qrow)
                else:
                    p = np.clip(st, PMIN, PMAX)
                    q = qfun(l, p, slo[i], shi[i])
                    err = (np.log1p(y_s[i]) <= q).astype(float)
                    out[i] = np.expm1(q)
                errs.setdefault(hh, []).append(err)
            for hh, lst_e in errs.items():
                pending.setdefault(hh, []).append((t + day * (hh + 1), np.mean(lst_e, axis=0)))
        by_g[g] = np.maximum.accumulate(np.clip(out[inv], 0.0, 1e6), axis=1)

    # Nested LOSO gamma selection
    scores_g = {g: r.score_rows(Q, y)['wis'] for g, Q in by_g.items()}
    season = e['season'].to_numpy()
    sel = np.empty_like(Q0)
    for sh in (2023, 2024, 2025):
        tr, te = season != sh, season == sh
        gs = min(gammas, key=lambda gg: scores_g[gg][tr].mean())
        sel[te] = by_g[gs][te]
    return sel


def main() -> None:
    # Important: Use ensemble_panel() order (sorted by model, location, reference_date, horizon),
    # matching exp5_baselines.py so Boot(e) draws match identically!
    e = r.ensemble_panel()
    e, Q0, y = pc.add_calendar_and_residuals(e)
    s0 = r.score_rows(Q0, y)
    boot = Boot(e, B=5000)

    # 1. Primary PSRA (circular exact_wis) and PSRA-QR (circular qratio)
    tab_exact = pc.build_lambda_table(e, estimator='exact_wis', k=3, min_n=100, test_seasons=(2023, 2024, 2025))
    tab_qrat = pc.build_lambda_table(e, estimator='qratio', k=3, min_n=100, test_seasons=(2023, 2024, 2025))
    Q_psra, lam_psra = pc.apply_psra(e, Q0, tab_exact, lambda_down=0.7)
    Q_psra_qr, lam_qr = pc.apply_psra(e, Q0, tab_qrat, lambda_down=0.7)

    # 2. v1 One-sided rule + Regression + ACI + PIT/CQR/PID baselines
    Q_v1, _ = r.apply_spec(e, Q0, gate_kind='ed_accel', ramp='lin2t1', bpos=True)
    reg = _run_ols_and_qr(e, Q0, y)
    Q_aci_sym = _run_aci_pooled(e, Q0, y, sym=True)
    Q_aci_asym = _run_aci_pooled(e, Q0, y, sym=False)
    Q_rum_seas = pc.run_rumack_pit(e, Q0, y, k=3, min_n=100)
    Q_rum_glob = pc.run_rumack_pit(e, Q0, y, k=None, min_n=100)
    Q_roll_pit = pc.run_rolling_pit(e, Q0, y, window_days=28, min_n=100)
    Q_cqr = pc.run_cqr_tails(e, Q0, y, window_days=28, min_n=100)
    Q_pid = pc.run_pid_scorecaster(e, Q0, y, lr=0.05)

    arms = [
        ('PSRA (exact WIS)', 'PSRA', Q_psra),
        ('PSRA-QR (quantile ratio)', 'PSRA', Q_psra_qr),
        ('v1 ED-accel upper-tail', 'Rule', Q_v1),
        ('OLS b56+ED (upper)', 'Regression', reg['ols_b56+ED_upper']),
        ('OLS b56+ED (symmetric)', 'Regression', reg['ols_b56+ED_sym']),
        ('QR b56+ED', 'Regression', reg['qr_b56+ED']),
        ('Rumack seasonal PIT (w+/-3)', 'PIT', Q_rum_seas),
        ('Rumack global PIT', 'PIT', Q_rum_glob),
        ('Rolling PIT (28d)', 'PIT', Q_roll_pit),
        ('Separate-tail CQR (28d)', 'Conformal', Q_cqr),
        ('PID scorecaster', 'Online', Q_pid),
        ('ACI symmetric (pooled, nested)', 'Conformal', Q_aci_sym),
        ('ACI asymmetric (pooled, nested)', 'Conformal', Q_aci_asym),
    ]

    rows = [_eval_arm(e, boot, s0, Q0, y, Q, lbl, fam) for lbl, fam, Q in arms]
    df_base = pd.DataFrame(rows)

    # Cross-verify against repo exp5_arm_stats.csv for shared arms
    exp5_path = ROOT / 'results' / 'revision' / 'exp5_arm_stats.csv'
    if exp5_path.exists():
        e5 = pd.read_csv(exp5_path)
        checks = {
            'v1 ED-accel upper-tail': 'focal_ED-accel_upper',
            'OLS b56+ED (upper)': 'ols_b56+ED_upper',
            'QR b56+ED': 'qr_b56+ED',
            'ACI symmetric (pooled, nested)': 'aci_sym_pooled_nested',
        }
        for lbl, arm5 in checks.items():
            row_v2 = df_base[df_base['arm'] == lbl].iloc[0]
            ref_l = e5[(e5.arm == arm5) & (e5.metric == 'd_logwis') & (e5.scheme == 'week') & (e5.scope == 'all')].iloc[0]
            ref_c = e5[(e5.arm == arm5) & (e5.metric == 'd_wis') & (e5.scheme == 'week') & (e5.scope == 'all')].iloc[0]
            np.testing.assert_allclose(row_v2['log_est'], ref_l['est'], atol=1e-6)
            np.testing.assert_allclose(row_v2['cnt_est'], ref_c['est'], atol=1e-4)
        print('ASSERT PASS: All shared v1/OLS/QR/ACI estimates match exp5_arm_stats.csv.')

    # 3. 5-phase decomposition for PSRA & PSRA-QR
    sp = r.score_rows(Q_psra, y)
    dl = sp['lwis'] - s0['lwis']
    dc = sp['wis'] - s0['wis']
    L0 = np.log1p(np.maximum(Q0, 0.0))
    W0 = L0[:, 21] - L0[:, 1]
    hit_floor = (L0[:, 11] - lam_psra * W0) < 0.0
    ed_neg = np.isfinite(e['ged0'].to_numpy(float)) & (e['ged0'].to_numpy(float) < 0.0)

    ph_rows = []
    for ph in ['turn_peak', 'shoulder', 'post_peak', 'stable', 'turn_trough']:
        m = (e['ph4'] == ph).to_numpy()
        ph_rows.append({
            'phase': ph,
            'n': int(m.sum()),
            'row_share_pct': float(100.0 * m.mean()),
            'orig_cov': float(s0['cov'][m].mean()),
            'psra_cov': float(sp['cov'][m].mean()),
            'orig_logwis': float(s0['lwis'][m].mean()),
            'd_log': float(dl[m].mean()),
            'log_gain_share_pct': float(100.0 * dl[m].sum() / dl.sum()),
            'orig_cntwis': float(s0['wis'][m].mean()),
            'd_cnt': float(dc[m].mean()),
            'cnt_gain_share_pct': float(100.0 * dc[m].sum() / dc.sum()),
            'lam_mean': float(lam_psra[m].mean()),
            'ed_neg_pct': float(100.0 * ed_neg[m].mean()),
            'floor_hit_pct': float(100.0 * hit_floor[m].mean()),
        })
    df_phase = pd.DataFrame(ph_rows)

    # 4. Per-season summary
    ps_rows = []
    for ss in (2023, 2024, 2025):
        p_row = df_base[df_base['arm'] == 'PSRA (exact WIS)'].iloc[0]
        q_row = df_base[df_base['arm'] == 'PSRA-QR (quantile ratio)'].iloc[0]
        v_row = df_base[df_base['arm'] == 'v1 ED-accel upper-tail'].iloc[0]
        ps_rows.append({
            'season': r.SEASON_LABEL[ss],
            'n': int((e['season'] == ss).sum()),
            'psra_log': float(p_row[f's{ss}_log']),
            'psra_log_lo': float(p_row[f's{ss}_log_lo']),
            'psra_log_hi': float(p_row[f's{ss}_log_hi']),
            'psra_qr_log': float(q_row[f's{ss}_log']),
            'v1_log': float(v_row[f's{ss}_log']),
            'psra_cnt': float(p_row[f's{ss}_cnt']),
            'psra_cnt_lo': float(p_row[f's{ss}_cnt_lo']),
            'psra_cnt_hi': float(p_row[f's{ss}_cnt_hi']),
            'psra_qr_cnt': float(q_row[f's{ss}_cnt']),
            'v1_cnt': float(v_row[f's{ss}_cnt']),
        })
    df_season = pd.DataFrame(ps_rows)

    # 5. Diagnostic directional miss asymmetry (matching v1 panel counts)
    pre_m = (e['ph4'] == 'turn_peak').to_numpy()
    post_m = (e['ph4'] == 'post_peak').to_numpy()
    stab_m = (e['ph4'] == 'stable').to_numpy()
    ed_hi = (e['ged0'].to_numpy(float) > 0.15)
    ed_mid = np.isfinite(e['ged0'].to_numpy(float)) & (np.abs(e['ged0'].to_numpy(float)) <= 0.05)

    diag = {
        'n_total': int(len(e)),
        'base_logwis': float(s0['lwis'].mean()),
        'base_cntwis': float(s0['wis'].mean()),
        'base_cov_all': float(s0['cov'].mean()),
        'pre': {'n': int(pre_m.sum()), 'cov': float(s0['cov'][pre_m].mean()), 'above': int(s0['above'][pre_m].sum()), 'below': int(s0['below'][pre_m].sum())},
        'pre_d_m1': {},
        'pre_d_0': {},
        'pre_d_p1': {},
        'post': {'n': int(post_m.sum()), 'cov': float(s0['cov'][post_m].mean()), 'above': int(s0['above'][post_m].sum()), 'below': int(s0['below'][post_m].sum())},
        'stable': {'n': int(stab_m.sum()), 'cov': float(s0['cov'][stab_m].mean()), 'above': int(s0['above'][stab_m].sum()), 'below': int(s0['below'][stab_m].sum())},
        'ed_gt_015': {'n': int(ed_hi.sum()), 'cov': float(s0['cov'][ed_hi].mean()), 'above': int(s0['above'][ed_hi].sum()), 'below': int(s0['below'][ed_hi].sum()),
                      'cov_lo': float(boot.ratio('week', s0['cov'], mask=ed_hi)['lo']), 'cov_hi': float(boot.ratio('week', s0['cov'], mask=ed_hi)['hi'])},
        'ed_near_0': {'n': int(ed_mid.sum()), 'cov': float(s0['cov'][ed_mid].mean()), 'above': int(s0['above'][ed_mid].sum()), 'below': int(s0['below'][ed_mid].sum()),
                      'cov_lo': float(boot.ratio('week', s0['cov'], mask=ed_mid)['lo']), 'cov_hi': float(boot.ratio('week', s0['cov'], mask=ed_mid)['hi'])},
        'floor_hit_n': int(hit_floor.sum()),
        'floor_hit_pct': float(100.0 * hit_floor.mean()),
    }
    d_wk = ((e['target_end_date'] - e['event_date']).dt.days // 7).to_numpy(float)
    for dv, key in [(-1, 'pre_d_m1'), (0, 'pre_d_0'), (1, 'pre_d_p1')]:
        dm = pre_m & (d_wk == dv)
        diag[key] = {'n': int(dm.sum()), 'cov': float(s0['cov'][dm].mean()), 'above': int(s0['above'][dm].sum()), 'below': int(s0['below'][dm].sum())}

    # Save seasonal lambda table for plotting
    tab_rows = [{'season': ts, 'horizon': h, 'week': w, 'lam_exact': tab_exact[(ts, h, w)], 'lam_qrat': tab_qrat[(ts, h, w)]}
                for (ts, h, w) in sorted(tab_exact)]

    outdir = ROOT / 'results' / 'v2'
    outdir.mkdir(parents=True, exist_ok=True)
    df_base.to_csv(outdir / 'baselines_table.csv', index=False)
    df_phase.to_csv(outdir / 'phase_decomp.csv', index=False)
    df_season.to_csv(outdir / 'per_season.csv', index=False)
    pd.DataFrame(tab_rows).to_csv(outdir / 'lambda_table.csv', index=False)
    main_json = {
        'diagnostic': diag,
        'psra': rows[0],
        'psra_qr': rows[1],
        'v1': rows[2],
    }
    (outdir / 'main_results.json').write_text(json.dumps(main_json, indent=2), encoding='utf-8')

    print('\n=== BASELINES TABLE ===')
    cols = ['arm', 'log_est', 'log_lo', 'log_hi', 'cnt_est', 'cnt_lo', 'cnt_hi', 'pre_log', 'post_log', 'cov_pre']
    print(df_base[cols].to_string(index=False))
    print('\n=== PHASE DECOMPOSITION ===')
    print(df_phase[['phase', 'n', 'd_log', 'log_gain_share_pct', 'd_cnt', 'cnt_gain_share_pct', 'lam_mean', 'floor_hit_pct']].to_string(index=False))


if __name__ == '__main__':
    main()
