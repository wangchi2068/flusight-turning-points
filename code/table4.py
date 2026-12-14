"""Table 4: paired differences with cluster-bootstrap intervals, one seed (B=10,000)."""
from paths import P
from causal_aci import QC, run, wis_vec

import json
import numpy as np
import pandas as pd

REV = P('out/rev.pkl')
OUT = P('out/table4.json')
B = 10000
SEED = 11


def boot_cluster(df, B=B, seed=SEED):
    """Vectorised cluster bootstrap; returns 95% limits for the two means."""
    cl = df.cl.unique()
    code = pd.Categorical(df.cl, categories=cl).codes
    n = len(cl)
    sw = np.bincount(code, weights=df.dw.to_numpy(), minlength=n)
    sc = np.bincount(code, weights=df.dc.to_numpy(), minlength=n)
    cn = np.bincount(code, minlength=n).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    tn = cn[idx].sum(axis=1)
    mw = sw[idx].sum(axis=1) / tn
    mc = sc[idx].sum(axis=1) / tn
    return [float(np.percentile(mw, 2.5)), float(np.percentile(mw, 97.5))], \
           [float(np.percentile(mc, 2.5)), float(np.percentile(mc, 97.5))]


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    e['reference_date'] = pd.to_datetime(e.reference_date)
    e = e.sort_values(['reference_date', 'location', 'horizon']).reset_index(drop=True)
    e['cl'] = e.season.astype(str) + '_' + e.location

    Q0 = e[QC].to_numpy(float); Y = e.y.to_numpy(float)
    m = e['median'].to_numpy(float); b = e.b56.to_numpy(float); dl = e.d56.to_numpy(float)
    m0 = e.med_log.to_numpy(float); s56 = e.s56.to_numpy(float)
    w0, c0 = wis_vec(Q0, Y)

    pos_med = (m > 0)[:, None]
    q_logscale = np.where(pos_med, np.expm1(m0[:, None] + s56[:, None] * (np.log1p(Q0) - m0[:, None])), Q0)
    q_logboth = np.where(pos_med, np.expm1(m0[:, None] + b[:, None] + s56[:, None] * (np.log1p(Q0) - m0[:, None])),
                         np.expm1(np.log1p(Q0) + b[:, None]))

    arms = {
        'Fixed-width, additive': np.clip(Q0 + dl[:, None], 0, None),
        'Fixed-width, multiplicative': np.clip(Q0 + ((np.exp(b) - 1) * (1 + m))[:, None], 0, None),
        'Log-location': np.expm1(np.log1p(Q0) + b[:, None]),
        'Log-scale rescaling': q_logscale,
        'Log-location + scale': q_logboth,
        'Online scale (ACI-style)': run(e, 'scalar', 0.05),
    }
    diffs = {}
    for k, Q in arms.items():
        w, c = wis_vec(Q, Y)
        diffs[k] = (w - w0, c - c0)

    plan = [
        ('Pre-peak', 'turn_peak', ['Fixed-width, additive', 'Fixed-width, multiplicative',
                                   'Log-location', 'Log-scale rescaling', 'Log-location + scale',
                                   'Online scale (ACI-style)']),
        ('Post-peak', 'post_peak', ['Fixed-width, additive', 'Fixed-width, multiplicative',
                                    'Log-location', 'Online scale (ACI-style)']),
        ('Stable', 'stable', ['Log-location', 'Online scale (ACI-style)']),
        ('Trough', 'turn_trough', ['Log-location']),
    ]
    rows = []
    for phase, ph, ks in plan:
        msk = (e.ph4 == ph).to_numpy()
        sub = e.loc[msk, ['cl']].copy()
        for k in ks:
            df = pd.DataFrame({'cl': sub.cl.to_numpy(),
                               'dw': diffs[k][0][msk], 'dc': diffs[k][1][msk]})
            ci_w, ci_c = boot_cluster(df)
            rows.append({'phase': phase, 'correction': k,
                         'd_wis': float(df.dw.mean()), 'd_wis_ci': ci_w,
                         'd_cov': float(df.dc.mean()), 'd_cov_ci': ci_c,
                         'n': int(msk.sum())})

    json.dump({'B': B, 'seed': SEED, 'rows': rows}, open(OUT, 'w'), indent=1)
    for r in rows:
        print(f"{r['phase']:10s} {r['correction']:30s} "
              f"{r['d_wis']:8.1f} [{r['d_wis_ci'][0]:7.1f},{r['d_wis_ci'][1]:7.1f}]  "
              f"{r['d_cov']:+.3f} [{r['d_cov_ci'][0]:+.3f},{r['d_cov_ci'][1]:+.3f}]")
    print('saved', OUT)


if __name__ == '__main__':
    main()
