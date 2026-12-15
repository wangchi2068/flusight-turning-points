"""Leading-ED Asymmetric Upper-Tail Recalibration (core method of the manuscript).

Evaluates exogenous NSSP emergency-department influenza-visit proportion
(hub/target-data/target-ed-visits-prop.csv) paired with a parameter-free
asymmetric upper-tail log recalibration operator w(tau) = max(0, 2*tau - 1):
  1. Lead-lag cross-correlation and pre-peak vs. post-peak ROC-AUC (ED vs. hosp).
  2. Ablation & comparison suite across 17,674 subnational ensemble forecasts
     with B=10,000 cluster-bootstrap 95% CIs (all-phase, per-season, by-phase,
     per-100k population WIS, and log WIS).
  3. Robustness under 14-day double reporting delay (both hosp & ED lagged 14d),
     2024-26 real-time hospital vintages, and 2025-26 simultaneous ED + hosp
     real-time archived snapshots.

Outputs: out/leading_ed.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from paths import P, VINT_DIR, VINT_ED_DIR

LEV = np.array([
    0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99,
])
QC = [f"q{int(round(l * 1000)):03d}" for l in LEV]
I_MAP = {round(l, 4): i for i, l in enumerate(LEV)}

W_FULL = np.ones(len(LEV))
W_UPPER_2T1 = np.clip(2.0 * LEV - 1.0, 0.0, 1.0)


def score_all(Q, y):
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    mm = Q[:, 11]
    w = np.zeros(len(Q))
    pb = np.zeros(len(Q))
    pa = np.zeros(len(Q))
    K = 0
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1.0 - lo, 4)
        l = Q[:, I_MAP[lo]]
        u = Q[:, I_MAP[hi]]
        a = 2.0 * lo
        w += (a / 2.0) * (u - l)
        pb += np.where(y < l, l - y, 0.0)
        pa += np.where(y > u, y - u, 0.0)
        K += 1
    wis = (0.5 * np.abs(y - mm) + w + pb + pa) / (K + 0.5)
    cov95 = ((Q[:, I_MAP[0.025]] <= y) & (y <= Q[:, I_MAP[0.975]])).astype(float)

    QL = np.log1p(Q)
    yl = np.log1p(y)
    mml = QL[:, 11]
    wl = np.zeros(len(Q))
    pbl = np.zeros(len(Q))
    pal = np.zeros(len(Q))
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1.0 - lo, 4)
        l = QL[:, I_MAP[lo]]
        u = QL[:, I_MAP[hi]]
        a = 2.0 * lo
        wl += (a / 2.0) * (u - l)
        pbl += np.where(yl < l, l - yl, 0.0)
        pal += np.where(yl > u, yl - u, 0.0)
    lwis = (0.5 * np.abs(yl - mml) + wl + pbl + pal) / (K + 0.5)
    return wis, cov95, lwis


def boot_ci(diff, cl, B=10000, seed=11):
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(cl, return_inverse=True)
    n_c = len(uc)
    sums = np.bincount(inv, weights=diff)
    cnts = np.bincount(inv)
    idx = rng.integers(0, n_c, size=(B, n_c))
    vals = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(diff.mean()), [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def auc_score(sig, pos_mask, neg_mask):
    m = (pos_mask | neg_mask) & np.isfinite(sig)
    y_b = pos_mask[m].astype(int)
    s_b = sig[m]
    n1 = int(y_b.sum())
    n0 = int(len(y_b) - n1)
    ranks = rankdata(s_b)
    return float((ranks[y_b == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def summarize_arm(Q_t, on, e, w0, lwt0, pop_100k, cl):
    Y = e['y'].to_numpy(float)
    wt, ct, lwt = score_all(Q_t, Y)
    d_all, ci_all = boot_ci(wt - w0, cl)
    d_p100k, ci_p100k = boot_ci((wt - w0) / pop_100k, cl)
    d_lw, ci_lw = boot_ci(lwt - lwt0, cl)
    phases = {}
    for ph in ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']:
        m = (e['ph4'] == ph).to_numpy()
        phases[ph] = {
            'n': int(m.sum()),
            'cov95': float(ct[m].mean()),
            'wis': float(wt[m].mean()),
            'delta_wis': float((wt[m] - w0[m]).mean()),
            'per100k_wis': float((wt[m] / pop_100k[m]).mean()),
            'log_wis': float(lwt[m].mean()),
        }
    seasons = {}
    for s in [2023, 2024, 2025]:
        ms = (e['season'] == s).to_numpy()
        ds, cis = boot_ci((wt - w0)[ms], cl[ms])
        seasons[str(s)] = {
            'n': int(ms.sum()),
            'wis': float(wt[ms].mean()),
            'orig_wis': float(w0[ms].mean()),
            'delta_wis': ds,
            'delta_ci': cis,
        }
    return {
        'trigger_rate': float(on.mean()),
        'all_wis': float(wt.mean()),
        'all_delta': d_all,
        'all_delta_ci': ci_all,
        'per100k_wis': float((wt / pop_100k).mean()),
        'per100k_delta': d_p100k,
        'per100k_ci': ci_p100k,
        'log_wis': float(lwt.mean()),
        'log_delta': d_lw,
        'log_ci': ci_lw,
        'phases': phases,
        'seasons': seasons,
    }


def est_b_lag14(df):
    rows_b = np.zeros(len(df))
    for _, idx in df.groupby('location', sort=False).groups.items():
        sub = df.loc[idx].sort_values(['reference_date', 'horizon'])
        t_dates = sub['target_end_date'].to_numpy()
        r_vals = sub['r'].to_numpy(float)
        refs = sub['reference_date'].to_numpy()
        for ii, rd in zip(sub.index, refs):
            m = (t_dates <= rd - np.timedelta64(14, 'D')) & (t_dates >= rd - np.timedelta64(56, 'D')) & np.isfinite(r_vals)
            rows_b[ii] = float(np.clip(np.median(r_vals[m]), -1.5, 1.5)) if m.sum() >= 6 else 0.0
    return rows_b


def main():
    rev = pd.read_pickle(P('out/rev.pkl'))
    e = rev[(rev['model'] == 'FluSight-ensemble') & (rev['location'] != 'US') & (rev['season'] < 2026)].copy()
    e = e.sort_values(['location', 'reference_date', 'horizon']).reset_index(drop=True)

    ed_path = Path(P('hub/target-data/target-ed-visits-prop.csv'))
    if not ed_path.exists():
        raise FileNotFoundError(f"Missing {ed_path}; fetch target-ed-visits-prop.csv from FluSight hub.")
    ed = pd.read_csv(ed_path, parse_dates=['date'])
    ed['location'] = ed['location'].astype(str).str.zfill(2)
    ed = ed.drop_duplicates(['date', 'location']).sort_values(['location', 'date'])
    ed['led'] = np.log(np.clip(ed['value'], 0, None) + 1e-3)
    ed['ged_raw'] = ed.groupby('location')['led'].diff()
    ed['ged0'] = ed.groupby('location')['ged_raw'].shift(1)
    ed['ged1'] = ed.groupby('location')['ged_raw'].shift(2)
    ed['ged2'] = ed.groupby('location')['ged_raw'].shift(3)

    truth = pd.read_csv(P('hub/target-data/target-hospital-admissions.csv'), parse_dates=['date'])
    truth['location'] = truth['location'].astype(str)
    truth = truth[['date', 'location', 'value']].drop_duplicates(['date', 'location']).sort_values(['location', 'date'])
    truth['l'] = np.log1p(truth['value'])
    truth['g_raw'] = truth.groupby('location')['l'].diff()
    truth['g0'] = truth.groupby('location')['g_raw'].shift(1)
    truth['g1'] = truth.groupby('location')['g_raw'].shift(2)

    # 1. Lead-lag correlation across 51 ED subnational jurisdictions
    th = truth[truth['location'] != 'US'].merge(
        ed[['date', 'location', 'value']].rename(columns={'value': 'ed'}),
        on=['date', 'location'], how='inner',
    )
    lead_lag = {}
    for k in [-2, -1, 0, 1, 2]:
        c = th.groupby('location').apply(lambda d: d['value'].corr(d['ed'].shift(-k)), include_groups=False).mean()
        lead_lag[str(k)] = float(c)

    e = e.merge(
        truth[['date', 'location', 'g0', 'g1']].rename(columns={'date': 'reference_date'}),
        on=['location', 'reference_date'], how='left',
    ).merge(
        ed[['date', 'location', 'ged0', 'ged1', 'ged2']].rename(columns={'date': 'reference_date'}),
        on=['location', 'reference_date'], how='left',
    )

    loc_df = pd.read_csv(P('hub/auxiliary-data/locations.csv'))
    loc_df['location'] = loc_df['location'].astype(str).str.zfill(2)
    pop_map = dict(zip(loc_df['location'], loc_df['population']))
    pop_100k = e['location'].map(pop_map).to_numpy(float) / 1e5

    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    w0 = e['orig_wis'].to_numpy(float)
    lw0 = e['orig_wislog'].to_numpy(float)
    b56 = e['b56'].to_numpy(float)
    g0 = e['g0'].to_numpy(float)
    g1 = e['g1'].to_numpy(float)
    ged0 = e['ged0'].to_numpy(float)
    ged1 = e['ged1'].to_numpy(float)
    ged2 = e['ged2'].to_numpy(float)
    cl = (e['season'].astype(str) + '_' + e['location'].astype(str)).to_numpy()

    # 2. Per-season AUC comparison
    auc_comp = {}
    for s in [2023, 2024, 2025]:
        ms = (e['season'] == s).to_numpy()
        pk = ms & (e['ph4'] == 'turn_peak').to_numpy()
        st = ms & (e['ph4'] == 'stable').to_numpy()
        pp = ms & (e['ph4'] == 'post_peak').to_numpy()
        auc_comp[str(s)] = {
            'g0_pk_vs_stab': auc_score(g0, pk, st),
            'ged0_pk_vs_stab': auc_score(ged0, pk, st),
            'g0_pk_vs_post': auc_score(g0, pk, pp),
            'ged0_pk_vs_post': auc_score(ged0, pk, pp),
        }

    # 3. Build comparison arms
    arms_spec = {
        'original': (np.zeros(len(Y), dtype=bool), np.zeros(23)),
        'uncond_sym': (np.ones(len(Y), dtype=bool), W_FULL),
        'uncond_upper': (b56 > 0, W_UPPER_2T1),
        'hosp_gate_sym_020': (np.isfinite(g0) & (g0 > 0.20), W_FULL),
        'hosp_accel_upper': (np.isfinite(g0) & np.isfinite(g1) & (g0 > 0) & (g0 >= g1) & (b56 > 0), W_UPPER_2T1),
        'ed_accel_sym': (np.isfinite(ged0) & np.isfinite(ged1) & (ged0 > 0) & (ged0 >= ged1) & (b56 > 0), W_FULL),
        'ed_pos_upper': (np.isfinite(ged0) & (ged0 > 0) & (b56 > 0), W_UPPER_2T1),
        'ed_accel_upper': (np.isfinite(ged0) & np.isfinite(ged1) & (ged0 > 0) & (ged0 >= ged1) & (b56 > 0), W_UPPER_2T1),
    }

    arms = {}
    arm_scores = {}
    for name, (on, wq) in arms_spec.items():
        if name == 'uncond_sym':
            Q_t = np.expm1(np.log1p(Q0) + b56[:, None] * wq[None, :])
        else:
            Q_t = np.where(on[:, None], np.expm1(np.log1p(Q0) + b56[:, None] * wq[None, :]), Q0)
        arms[name] = summarize_arm(Q_t, on, e, w0, lw0, pop_100k, cl)
        if name in ('hosp_accel_upper', 'ed_accel_upper'):
            arm_scores[name] = score_all(Q_t, Y)

    # Direct paired bootstrap comparison: (ED-accel + upper) minus (Hosp-accel + upper)
    we, _, lwe = arm_scores['ed_accel_upper']
    wh, _, lwh = arm_scores['hosp_accel_upper']
    de_all, cie_all = boot_ci(we - wh, cl)
    de_p100, cie_p100 = boot_ci((we - wh) / pop_100k, cl)
    de_lw, cie_lw = boot_ci(lwe - lwh, cl)
    paired_ed_vs_hosp_accel = {
        'all_delta': de_all,
        'all_delta_ci': cie_all,
        'per100k_delta': de_p100,
        'per100k_ci': cie_p100,
        'log_delta': de_lw,
        'log_ci': cie_lw,
    }

    # 4. 1-parameter LOSO threshold sweep on ED growth ged0 + upper_2t1
    grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    loso_on = np.zeros(len(Y), dtype=bool)
    loso_folds = {}
    for sh in [2023, 2024, 2025]:
        tr = (e['season'] != sh).to_numpy()
        te = (e['season'] == sh).to_numpy()
        bt, btr = None, 1e9
        for tau in grid:
            on = np.isfinite(ged0) & (ged0 > tau) & (b56 > 0)
            Q_t = np.where(on[:, None], np.expm1(np.log1p(Q0) + b56[:, None] * W_UPPER_2T1[None, :]), Q0)
            wt, _, _ = score_all(Q_t, Y)
            if wt[tr].mean() < btr:
                btr = wt[tr].mean()
                bt = tau
        on = np.isfinite(ged0) & (ged0 > bt) & (b56 > 0)
        loso_on[te] = on[te]
        loso_folds[str(sh)] = {'tau_star': bt, 'trigger_rate': float(on[te].mean())}
    Q_loso = np.where(loso_on[:, None], np.expm1(np.log1p(Q0) + b56[:, None] * W_UPPER_2T1[None, :]), Q0)
    arms['ed_loso_upper'] = summarize_arm(Q_loso, loso_on, e, w0, lw0, pop_100k, cl)
    arms['ed_loso_upper']['folds'] = loso_folds

    # 5. Robustness of ED-accel + upper_2t1 (lag-14 double delay & real-time vintages)
    robustness = {}
    b_lag14 = est_b_lag14(e)
    on14 = np.isfinite(ged1) & np.isfinite(ged2) & (ged1 > 0) & (ged1 >= ged2) & (b_lag14 > 0)
    Q14 = np.where(on14[:, None], np.expm1(np.log1p(Q0) + b_lag14[:, None] * W_UPPER_2T1[None, :]), Q0)
    robustness['lag14_double_delay'] = summarize_arm(Q14, on14, e, w0, lw0, pop_100k, cl)

    # 2024-26 real-time hospital vintages & 2025-26 simultaneous ED+hosp vintages
    vint_h_dir = VINT_DIR()
    vint_ed_dir = VINT_ED_DIR()
    if not (vint_h_dir / 'manifest.json').exists():
        raise FileNotFoundError(
            f'Historical hospital snapshots not found ({vint_h_dir}/manifest.json). Run '
            '`python3 code/build_vintages.py $FLUSIGHT_STUDY/hub $FLUSIGHT_STUDY` (or set FLUSIGHT_VINTAGES).')
    if not (vint_ed_dir / 'manifest.json').exists():
        raise FileNotFoundError(
            f'Historical ED snapshots not found ({vint_ed_dir}/manifest.json). Run '
            '`python3 code/build_vintages.py $FLUSIGHT_STUDY/hub $FLUSIGHT_STUDY` (or set FLUSIGHT_VINTAGES_ED).')
    man_h = json.loads((vint_h_dir / 'manifest.json').read_text(encoding='utf-8'))
    need_h = set(e.loc[e['season'].isin([2024, 2025]), 'reference_date'].dt.strftime('%Y-%m-%d'))
    if need_h - set(man_h):
        raise ValueError(f'Hospital snapshot manifest lacks reference dates: {sorted(need_h - set(man_h))[:5]} ...')
    snap_h = {}
    for _, sha in man_h.items():
        if sha not in snap_h:
            dv = pd.read_csv(vint_h_dir / f'{sha}.csv')
            dv['date'] = pd.to_datetime(dv['date'])
            dv['location'] = dv['location'].astype(str)
            dv['value'] = pd.to_numeric(dv['value'], errors='coerce')
            snap_h[sha] = dv[['date', 'location', 'value']].dropna().drop_duplicates(['date', 'location'])

    b_rt = np.zeros(len(e))
    for loc, idx in e.groupby('location', sort=False).groups.items():
        sub = e.loc[idx].sort_values(['reference_date', 'horizon'])
        t_dates = sub['target_end_date'].to_numpy()
        med_logs = sub['med_log'].to_numpy(float)
        refs = sub['reference_date'].to_numpy()
        for ii, rd in zip(sub.index, refs):
            sha = man_h.get(pd.Timestamp(rd).strftime('%Y-%m-%d'))
            if not sha:
                continue
            sv = snap_h[sha]
            sv_loc = sv[sv['location'] == loc].set_index('date')['value']
            m = (t_dates <= rd - np.timedelta64(7, 'D')) & (t_dates >= rd - np.timedelta64(56, 'D'))
            if m.sum() >= 6:
                ys = pd.to_datetime(t_dates[m]).map(sv_loc).to_numpy(float)
                ok = np.isfinite(ys)
                if ok.sum() >= 6:
                    b_rt[ii] = float(np.clip(np.median(np.log1p(ys[ok]) - med_logs[m][ok]), -1.5, 1.5))

    m2426 = (e['season'].isin([2024, 2025])).to_numpy()
    on_fin2426 = arms_spec['ed_accel_upper'][0][m2426]
    on_rt2426 = (np.isfinite(ged0) & np.isfinite(ged1) & (ged0 > 0) & (ged0 >= ged1) & (b_rt > 0))[m2426]

    Q_fin2426 = np.where(on_fin2426[:, None], np.expm1(np.log1p(Q0[m2426]) + b56[m2426, None] * W_UPPER_2T1[None, :]), Q0[m2426])
    Q_rt2426 = np.where(on_rt2426[:, None], np.expm1(np.log1p(Q0[m2426]) + b_rt[m2426, None] * W_UPPER_2T1[None, :]), Q0[m2426])
    wf24, cf24, _ = score_all(Q_fin2426, Y[m2426])
    wr24, cr24, _ = score_all(Q_rt2426, Y[m2426])
    df24, cif24 = boot_ci(wf24 - w0[m2426], cl[m2426])
    dr24, cir24 = boot_ci(wr24 - w0[m2426], cl[m2426])
    robustness['vintages_2426'] = {
        'n': int(m2426.sum()),
        'orig_wis': float(w0[m2426].mean()),
        'final_wis': float(wf24.mean()),
        'final_delta': df24,
        'final_ci': cif24,
        'final_trigger': float(on_fin2426.mean()),
        'rt_hosp_wis': float(wr24.mean()),
        'rt_hosp_delta': dr24,
        'rt_hosp_ci': cir24,
        'rt_hosp_trigger': float(on_rt2426.mean()),
    }

    # Simultaneous ED + hosp real-time snapshots on 2025-26 season
    man_ed = json.loads((vint_ed_dir / 'manifest.json').read_text(encoding='utf-8'))
    need_e = set(e.loc[e['season'] == 2025, 'reference_date'].dt.strftime('%Y-%m-%d'))
    if need_e - set(man_ed):
        raise ValueError(f'ED snapshot manifest lacks reference dates: {sorted(need_e - set(man_ed))[:5]} ...')
    snap_ed = {}
    for _, sha in man_ed.items():
        if sha not in snap_ed:
            de = pd.read_csv(vint_ed_dir / f'{sha}.csv')
            de['date'] = pd.to_datetime(de['date'])
            de['location'] = de['location'].astype(str).str.zfill(2)
            de['value'] = pd.to_numeric(de['value'], errors='coerce')
            de = de.dropna().drop_duplicates(['date', 'location']).sort_values(['location', 'date'])
            de['led'] = np.log(np.clip(de['value'], 0, None) + 1e-3)
            snap_ed[sha] = de

    ged0_rt = np.full(len(e), np.nan)
    ged1_rt = np.full(len(e), np.nan)
    for loc, idx in e[e['season'] == 2025].groupby('location', sort=False).groups.items():
        sub = e.loc[idx]
        for ii, rd in zip(sub.index, sub['reference_date']):
            sha = man_ed.get(pd.Timestamp(rd).strftime('%Y-%m-%d'))
            if not sha:
                continue
            de_loc = snap_ed[sha]
            de_loc = de_loc[de_loc['location'] == loc].set_index('date')['led']
            t1 = pd.Timestamp(rd) - pd.Timedelta(days=7)
            t2 = pd.Timestamp(rd) - pd.Timedelta(days=14)
            t3 = pd.Timestamp(rd) - pd.Timedelta(days=21)
            if t1 in de_loc.index and t2 in de_loc.index and t3 in de_loc.index:
                ged0_rt[ii] = float(de_loc.loc[t1] - de_loc.loc[t2])
                ged1_rt[ii] = float(de_loc.loc[t2] - de_loc.loc[t3])

    m25 = (e['season'] == 2025).to_numpy()
    on_fin25 = arms_spec['ed_accel_upper'][0][m25]
    on_both25 = (np.isfinite(ged0_rt) & np.isfinite(ged1_rt) & (ged0_rt > 0) & (ged0_rt >= ged1_rt) & (b_rt > 0))[m25]
    Q_fin25 = np.where(on_fin25[:, None], np.expm1(np.log1p(Q0[m25]) + b56[m25, None] * W_UPPER_2T1[None, :]), Q0[m25])
    Q_both25 = np.where(on_both25[:, None], np.expm1(np.log1p(Q0[m25]) + b_rt[m25, None] * W_UPPER_2T1[None, :]), Q0[m25])
    wf25, _, _ = score_all(Q_fin25, Y[m25])
    wb25, _, _ = score_all(Q_both25, Y[m25])
    Q_ls_fin25 = np.expm1(np.log1p(Q0[m25]) + b56[m25, None])
    Q_ls_rt25 = np.expm1(np.log1p(Q0[m25]) + b_rt[m25, None])
    w_ls_fin25, _, _ = score_all(Q_ls_fin25, Y[m25])
    w_ls_rt25, _, _ = score_all(Q_ls_rt25, Y[m25])
    pk25 = (e.loc[m25, 'ph4'] == 'turn_peak').to_numpy()
    df25, cif25 = boot_ci(wf25 - w0[m25], cl[m25])
    db25, cib25 = boot_ci(wb25 - w0[m25], cl[m25])
    robustness['vintages_2526_simultaneous'] = {
        'n': int(m25.sum()),
        'orig_wis': float(w0[m25].mean()),
        'final_wis': float(wf25.mean()),
        'final_delta': df25,
        'final_ci': cif25,
        'final_trigger': float(on_fin25.mean()),
        'final_prepeak_logshift_wis': float(w_ls_fin25[pk25].mean()),
        'rt_both_wis': float(wb25.mean()),
        'rt_both_delta': db25,
        'rt_both_ci': cib25,
        'rt_both_trigger': float(on_both25.mean()),
        'rt_hosp_prepeak_logshift_wis': float(w_ls_rt25[pk25].mean()),
        'rt_ed_t1_available_share': float(np.isfinite(ged0_rt[m25]).mean()),
        'ed_snapshots_used': len(snap_ed),
    }

    # 6. US national series check for ED-accel + upper-tail
    us_df = rev[(rev['model'] == 'FluSight-ensemble') & (rev['location'] == 'US') & (rev['season'] < 2026)].copy()
    us_df = us_df.merge(ed[['date', 'location', 'ged0', 'ged1']].rename(columns={'date': 'reference_date'}),
                        on=['location', 'reference_date'], how='left')
    Q_us = us_df[QC].to_numpy(float)
    Y_us = us_df['y'].to_numpy(float)
    b_us = us_df['b56'].to_numpy(float)
    w0_us = us_df['orig_wis'].to_numpy(float)
    c0_us = us_df['orig_cov95'].to_numpy(float)
    on_us = (np.isfinite(us_df['ged0']) & np.isfinite(us_df['ged1'])
             & (us_df['ged0'] > 0) & (us_df['ged0'] >= us_df['ged1']) & (b_us > 0)).to_numpy()
    Q_us_t = np.where(on_us[:, None], np.expm1(np.log1p(Q_us) + b_us[:, None] * W_UPPER_2T1[None, :]), Q_us)
    w_us, c_us, _ = score_all(Q_us_t, Y_us)
    us_pk = (us_df['ph4'] == 'turn_peak').to_numpy()
    us_pp = (us_df['ph4'] == 'post_peak').to_numpy()
    us_national = {
        'n': int(len(us_df)),
        'trigger_rate': float(on_us.mean()),
        'orig_all_wis': float(w0_us.mean()),
        'ed_all_wis': float(w_us.mean()),
        'all_delta': float((w_us - w0_us).mean()),
        'turn_peak': {'n': int(us_pk.sum()), 'orig_cov': float(c0_us[us_pk].mean()), 'ed_cov': float(c_us[us_pk].mean()),
                      'orig_wis': float(w0_us[us_pk].mean()), 'ed_wis': float(w_us[us_pk].mean())},
        'post_peak': {'n': int(us_pp.sum()), 'orig_cov': float(c0_us[us_pp].mean()), 'ed_cov': float(c_us[us_pp].mean()),
                      'orig_wis': float(w0_us[us_pp].mean()), 'ed_wis': float(w_us[us_pp].mean())},
    }

    out = {
        'lead_lag_corr': lead_lag,
        'auc_comparison': auc_comp,
        'arms': arms,
        'paired_ed_vs_hosp_accel': paired_ed_vs_hosp_accel,
        'robustness': robustness,
        'us_national': us_national,
    }
    out_p = P('out/leading_ed.json')
    json.dump(out, open(out_p, 'w'), indent=1)
    print('saved', out_p)
    print('lead_lag_corr:', {k: round(v, 4) for k, v in lead_lag.items()})
    for nm in ['original', 'uncond_sym', 'uncond_upper', 'hosp_gate_sym_020', 'hosp_accel_upper',
               'ed_accel_sym', 'ed_pos_upper', 'ed_accel_upper', 'ed_loso_upper']:
        a = arms[nm]
        print(f"  {nm:18s}: trig={a['trigger_rate']:.3f} all={a['all_wis']:.2f} "
              f"d={a['all_delta']:+.2f} [{a['all_delta_ci'][0]:+.2f},{a['all_delta_ci'][1]:+.2f}] "
              f"pk={a['phases']['turn_peak']['wis']:.1f}({a['phases']['turn_peak']['cov95']:.3f}) "
              f"pp={a['phases']['post_peak']['wis']:.1f}({a['phases']['post_peak']['cov95']:.3f})")
    print('robustness:', json.dumps(robustness, indent=1))


if __name__ == '__main__':
    main()
