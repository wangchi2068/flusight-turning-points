"""Growth gate: causal lag-1 log-growth rules, Tables 8-11, and LOSO ablations.

Signal g0 at forecast origin t is the week-on-week log growth of the latest
fully observed week strictly preceding t:
    g0(t) = log(1 + y_{t-7}) - log(1 + y_{t-14}),
matching the target_end_date <= reference_date - 7d availability rule used by
the bias windows and online scale updates (no horizon-0 target leakage).

Outputs:
  out/gate.json       Tables 8-11, cluster bootstrap (B=10,000), LOSO & ablations
  out/rev2_gate.csv   Threshold sweep for log-location and multiplicative arms
  out/diag3_A.json    Season-by-phase contribution table at tau=0.20 (Table 11)
"""
from paths import P

import json
import numpy as np
import pandas as pd

REV = P('out/rev.pkl')
TRUTH = P('hub/target-data/target-hospital-admissions.csv')
OUT = P('out/gate.json')
OUT_CSV = P('out/rev2_gate.csv')
OUT_DIAG = P('out/diag3_A.json')

TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
REPORT_TAUS = [0.05, 0.10, 0.15, 0.20, 0.30]
PHASES = ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']
LEV = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f"q{int(round(l * 1000)):03d}" for l in LEV]
I_MAP = {round(l, 4): i for i, l in enumerate(LEV)}


def wis_vec(Q, y):
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    mm = Q[:, 11]
    w = np.zeros(len(Q))
    pb = np.zeros(len(Q))
    pa = np.zeros(len(Q))
    K = 0
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1 - lo, 4)
        if hi not in I_MAP:
            continue
        l = Q[:, I_MAP[lo]]
        u = Q[:, I_MAP[hi]]
        a = 2 * lo
        w += (a / 2) * (u - l)
        pb += np.where(y < l, l - y, 0.0)
        pa += np.where(y > u, y - u, 0.0)
        K += 1
    return (0.5 * np.abs(y - mm) + w + pb + pa) / (K + 0.5)


def auc_roc(scores, labels):
    """Exact rank-based ROC-AUC for binary labels (1=positive, 0=negative)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos = (y == 1)
    neg = (y == 0)
    n1 = int(pos.sum())
    n0 = int(neg.sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    ranks = pd.Series(s).rank(method='average').to_numpy()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def load():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    truth = pd.read_csv(TRUTH)
    truth['date'] = pd.to_datetime(truth['date'])
    truth['location'] = truth['location'].astype(str)
    truth = (truth[['date', 'location', 'value']]
             .drop_duplicates(['date', 'location'])
             .sort_values(['location', 'date']))
    truth['l'] = np.log1p(truth['value'])
    # Strictly causal lag-1 growth available at reference_date t:
    # g0(t) = log(1 + y_{t-7}) - log(1 + y_{t-14})
    grp = truth.groupby('location')['l']
    truth['g_raw'] = grp.diff()
    truth['g0'] = truth.groupby('location')['g_raw'].shift(1)
    truth['gprev'] = truth.groupby('location')['g_raw'].shift(2)
    truth['g2wk'] = (grp.shift(1) - grp.shift(3)) / 2.0

    e['reference_date'] = pd.to_datetime(e['reference_date'])
    e['target_end_date'] = pd.to_datetime(e['target_end_date'])
    e['event_date'] = pd.to_datetime(e['event_date'])
    e = e.merge(truth[['date', 'location', 'g0', 'gprev', 'g2wk']],
                left_on=['reference_date', 'location'],
                right_on=['date', 'location'], how='left')
    if e['g0'].isna().any() or e['gprev'].isna().any() or e['g2wk'].isna().any():
        raise SystemExit('Missing causal growth signal rows')

    # Compute multiplicative fixed-width arm WIS row-by-row for Table 9B
    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    m = e['median'].to_numpy(float)
    b = e['b56'].to_numpy(float)
    Q_mul = np.clip(Q0 + ((np.exp(b) - 1.0) * (1.0 + m))[:, None], 0, None)
    e['mul_wis'] = wis_vec(Q_mul, Y)
    return e


def gated_mask(mask, alt_wis, orig_wis):
    return np.where(mask, alt_wis, orig_wis)


def boot_delta(e, diff_vec, B=10000, seed=42):
    df = pd.DataFrame({'season': e.season.to_numpy(), 'loc': e.location.to_numpy(), 'd': diff_vec})
    df['cl'] = df.season.astype(str) + '_' + df.loc[:, 'loc']
    cl = df.cl.unique()
    code = pd.Categorical(df.cl, categories=cl).codes
    n = len(cl)
    sw = np.bincount(code, weights=df.d.to_numpy(), minlength=n)
    cn = np.bincount(code, minlength=n).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    draws = sw[idx].sum(axis=1) / cn[idx].sum(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def soft_gated_wis(e, scale_tau):
    """Continuous linear weight w = clip(g0 / scale_tau, 0, 1) on log-location shift."""
    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    b = e['b56'].to_numpy(float)
    w = np.clip(e['g0'].to_numpy(float) / scale_tau, 0.0, 1.0)
    Q_soft = np.expm1(np.log1p(Q0) + (w * b)[:, None])
    return wis_vec(Q_soft, Y)


def main():
    e = load()
    orig = e.orig_wis.to_numpy()
    logw = e.logshift_wis.to_numpy()
    mulw = e.mul_wis.to_numpy()
    n_all = len(e)

    R = {'n': int(n_all), 'orig_wis': float(orig.mean()), 'taus': TAUS}

    # Table 8: pre-peak coverage by causal lag-1 growth bin + phase trigger rates (>0.15)
    bins = [-9.0, -0.15, -0.05, 0.05, 0.15, 9.0]
    labels = ['<-0.15', '-0.15~-0.05', '-0.05~0.05', '0.05~0.15', '>0.15']
    pk = e[e.ph4 == 'turn_peak'].copy()
    pk['gbin'] = pd.cut(pk['g0'], bins=bins, labels=labels)
    t8 = []
    for lab in labels:
        g = pk[pk.gbin == lab]
        t8.append({
            'bin': lab,
            'n': int(len(g)),
            'cov95': float(g.orig_cov95.mean()),
            'above_upper': float((g.y > g.q975).mean()),
            'below_lower': float((g.y < g.q025).mean()),
            'wis': float(g.orig_wis.mean()),
        })
    R['table8_growth'] = t8
    R['trigger_gt_015_by_phase'] = {
        ph: float((e.loc[e.ph4 == ph, 'g0'] > 0.15).mean()) for ph in PHASES
    }

    # Unconditional phase deltas (fixing earlier -91.3 error -> +23.6)
    R['unconditional_wis'] = float(logw.mean())
    R['unconditional_phase_delta'] = {
        ph: float((logw - orig)[(e.ph4 == ph).to_numpy()].mean()) for ph in PHASES
    }

    # Table 9A & 9B + rev2_gate.csv
    gate_rows = []
    phase_delta = {}
    pk_mask = (e.ph4 == 'turn_peak').to_numpy()
    for tau in REPORT_TAUS:
        u = (e.g0 > tau).to_numpy()
        trig = float(u.mean())
        rec = float((u & pk_mask).sum() / pk_mask.sum())
        prec = float((u & pk_mask).sum() / u.sum()) if u.sum() else 0.0
        for arm_name, alt_w in [('log', logw), ('mul', mulw)]:
            gw = gated_mask(u, alt_w, orig)
            dw = gw - orig
            ph_d = {ph: float(dw[(e.ph4 == ph).to_numpy()].mean()) for ph in PHASES}
            gate_rows.append({
                'tau': tau,
                'arm': arm_name,
                'share_on': round(trig, 4),
                'recall': round(rec, 4),
                'precision': round(prec, 4),
                'total_delta': round(float(dw.sum()), 1),
                'mean_delta': round(float(dw.mean()), 3),
                'turn': round(ph_d['turn_peak'], 2),
                'post': round(ph_d['post_peak'], 2),
                'stable': round(ph_d['stable'], 2),
                'shoulder': round(ph_d['shoulder'], 2),
                'trough': round(ph_d['turn_trough'], 2),
                'overall': round(float(gw.mean()), 3),
                'orig': round(float(orig.mean()), 3),
            })
            if arm_name == 'log':
                phase_delta[str(tau)] = {
                    **ph_d,
                    'trigger': trig,
                    'recall': rec,
                    'precision': prec,
                    'overall': float(gw.mean()),
                    'mean_delta': float(dw.mean()),
                }

    pd.DataFrame(gate_rows).to_csv(OUT_CSV, index=False)
    R['phase_delta'] = phase_delta
    R['strategies'] = {
        'unconditional': float(logw.mean()),
        'gate_0.15': phase_delta['0.15']['overall'],
        'gate_0.2': phase_delta['0.2']['overall'],
        'gate_0.3': phase_delta['0.3']['overall'],
    }
    R['by_tau'] = {str(t): float(gated_mask((e.g0 > t).to_numpy(), logw, orig).mean()) for t in TAUS}
    R['peak_rule'] = {
        'tau': 0.20,
        'recall': phase_delta['0.2']['recall'],
        'precision': phase_delta['0.2']['precision'],
        'trough_trigger': float((e.loc[e.ph4 == 'turn_trough', 'g0'] > 0.20).mean()),
    }

    # Table 10: per-season at tau=0.20 + B=10,000 CI + LOSO
    per = {}
    u20 = (e.g0 > 0.20).to_numpy()
    for s in sorted(e.season.unique()):
        m_s = (e.season == s).to_numpy()
        gw_s = gated_mask(u20[m_s], logw[m_s], orig[m_s])
        per[str(int(s))] = {
            'orig': float(orig[m_s].mean()),
            'gated': float(gw_s.mean()),
            'delta': float((gw_s - orig[m_s]).mean()),
            'trigger': float(u20[m_s].mean()),
        }
    R['by_season'] = per
    R['pooled_delta_ci'] = boot_delta(e, gated_mask(u20, logw, orig) - orig, B=10000, seed=11)

    loso = {}
    in_season_best = {}
    for s in sorted(e.season.unique()):
        m_tr = (e.season != s).to_numpy()
        m_te = (e.season == s).to_numpy()
        tau_star = min(TAUS, key=lambda t: gated_mask((e.g0 > t).to_numpy()[m_tr], logw[m_tr], orig[m_tr]).mean())
        u_te = (e.g0 > tau_star).to_numpy()[m_te]
        gw_te = gated_mask(u_te, logw[m_te], orig[m_te])
        loso[str(int(s))] = {
            'tau_star': float(tau_star),
            'delta': float((gw_te - orig[m_te]).mean()),
            'gated': float(gw_te.mean()),
            'trigger': float(u_te.mean()),
        }
        tau_in = min(TAUS, key=lambda t: gated_mask((e.g0 > t).to_numpy()[m_te], logw[m_te], orig[m_te]).mean())
        gw_in = gated_mask((e.g0 > tau_in).to_numpy()[m_te], logw[m_te], orig[m_te])
        in_season_best[str(int(s))] = {
            'tau_in': float(tau_in),
            'delta': float((gw_in - orig[m_te]).mean()),
        }
    R['loso'] = loso
    R['in_season_best'] = in_season_best

    # Table 11 & diag3_A.json: season-by-phase contribution + ROC-AUC + 0-7d post-peak mean
    diag3_rows = []
    sdecomp = {}
    post_0_7 = {}
    for s in sorted(e.season.unique()):
        sub = e[e.season == s]
        N_s = len(sub)
        tot_d = 0.0
        parts = {}
        for ph in PHASES:
            sp = sub[sub.ph4 == ph]
            u_sp = (sp.g0 > 0.20).to_numpy()
            dw_sp = np.where(u_sp, sp.logshift_wis.to_numpy(), sp.orig_wis.to_numpy()) - sp.orig_wis.to_numpy()
            trig_sp = float(u_sp.mean())
            cond_d = float((sp.logshift_wis - sp.orig_wis)[u_sp].mean()) if u_sp.any() else 0.0
            mean_d_ph = float(dw_sp.mean())
            contrib_season = mean_d_ph * len(sp) / N_s
            parts[ph] = contrib_season
            tot_d += contrib_season
            diag3_rows.append({
                'season': int(s),
                'phase': ph,
                'n': int(len(sp)),
                'trig': trig_sp,
                'cond_dlog': cond_d,
                'contrib': mean_d_ph,
                'season_contrib': contrib_season,
                'orig': float(sp.orig_wis.mean()),
                'logshift': float(sp.logshift_wis.mean()),
            })
        ps = sub[sub.ph4.isin(['turn_peak', 'stable'])]
        auc_s = auc_roc(ps.g0.to_numpy(), (ps.ph4 == 'turn_peak').astype(int).to_numpy())
        parts['total'] = tot_d
        parts['auc_g0'] = auc_s
        sdecomp[str(int(s))] = parts

        # Post-peak forecasts issued 0-7 days after peak
        re_days = (sub.reference_date - sub.event_date).dt.days
        pp07 = sub[(sub.ph4 == 'post_peak') & (re_days >= 0) & (re_days <= 7)]
        if len(pp07):
            dw_07 = np.where((pp07.g0 > 0.20).to_numpy(), pp07.logshift_wis.to_numpy(), pp07.orig_wis.to_numpy()) - pp07.orig_wis.to_numpy()
            post_0_7[str(int(s))] = float(dw_07.mean())

    R['table11_sdecomp'] = sdecomp
    R['post_peak_0_7d_delta'] = post_0_7
    json.dump(diag3_rows, open(OUT_DIAG, 'w'), indent=1)

    # Gate ablations under 3-fold LOSO (second revision round)
    soft_grid = [0.20, 0.30, 0.40, 0.50, 0.60, 0.80]
    soft_wis_cache = {sc: soft_gated_wis(e, sc) for sc in soft_grid}
    ablation_defs = {
        'hard_1wk': ('TAUS', lambda t: (e.g0 > t).to_numpy()),
        'smooth_2wk': ('TAUS', lambda t: (e.g2wk > t).to_numpy()),
        'non_decel': ('TAUS', lambda t: ((e.g0 > t) & (e.g0 >= e.gprev)).to_numpy()),
    }
    ablations = {}
    for name, (_, mask_fn) in ablation_defs.items():
        # Pooled best
        best_t = min(TAUS, key=lambda t: gated_mask(mask_fn(t), logw, orig).mean())
        pooled_wis = float(gated_mask(mask_fn(best_t), logw, orig).mean())
        loso_res = {}
        for s in sorted(e.season.unique()):
            m_tr = (e.season != s).to_numpy()
            m_te = (e.season == s).to_numpy()
            t_star = min(TAUS, key=lambda t: gated_mask(mask_fn(t)[m_tr], logw[m_tr], orig[m_tr]).mean())
            gw_te = gated_mask(mask_fn(t_star)[m_te], logw[m_te], orig[m_te])
            loso_res[str(int(s))] = {
                'tau_star': float(t_star),
                'delta': float((gw_te - orig[m_te]).mean()),
                'trigger': float(mask_fn(t_star)[m_te].mean()),
            }
        ablations[name] = {
            'pooled_best_tau': float(best_t),
            'pooled_wis': pooled_wis,
            'pooled_delta': pooled_wis - float(orig.mean()),
            'loso': loso_res,
            'loso_mean_delta': float(np.mean([v['delta'] for v in loso_res.values()])),
        }

    # Soft linear weighting ablation
    best_sc = min(soft_grid, key=lambda sc: soft_wis_cache[sc].mean())
    soft_loso = {}
    for s in sorted(e.season.unique()):
        m_tr = (e.season != s).to_numpy()
        m_te = (e.season == s).to_numpy()
        sc_star = min(soft_grid, key=lambda sc: soft_wis_cache[sc][m_tr].mean())
        soft_loso[str(int(s))] = {
            'tau_star': float(sc_star),
            'delta': float((soft_wis_cache[sc_star][m_te] - orig[m_te]).mean()),
        }
    ablations['soft_linear'] = {
        'pooled_best_tau': float(best_sc),
        'pooled_wis': float(soft_wis_cache[best_sc].mean()),
        'pooled_delta': float(soft_wis_cache[best_sc].mean() - orig.mean()),
        'loso': soft_loso,
        'loso_mean_delta': float(np.mean([v['delta'] for v in soft_loso.values()])),
    }
    R['ablations'] = ablations

    json.dump(R, open(OUT, 'w'), indent=1)
    print(f"CAUSAL GATE orig={R['orig_wis']:.2f} uncond={R['unconditional_wis']:.2f} "
          f"uncond_shoulder={R['unconditional_phase_delta']['shoulder']:+.2f}")
    print(f"tau=0.20 pooled={R['strategies']['gate_0.2']:.2f} CI={R['pooled_delta_ci']}")
    print("LOSO hard_1wk:", {k: (v['tau_star'], round(v['delta'], 2)) for k, v in loso.items()})
    print("Ablations LOSO mean delta:", {k: round(v['loso_mean_delta'], 2) for k, v in ablations.items()})


if __name__ == '__main__':
    main()
