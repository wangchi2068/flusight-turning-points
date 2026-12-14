"""Tables and bootstrap intervals for the causal online scale and quantile trackers."""
from paths import P
from causal_aci import QC, run, wis_vec, logwis_vec

import json
import numpy as np
import pandas as pd

d = pd.read_pickle(P('out/rev.pkl'))
e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
e['reference_date'] = pd.to_datetime(e.reference_date)
e = e.sort_values(['reference_date', 'location', 'horizon']).reset_index(drop=True)
y = e.y.to_numpy(float); Q0 = e[QC].to_numpy(float)


def phase_stats(Qa, ph):
    m = (e.ph4 == ph).to_numpy()
    w, c = wis_vec(Qa[m], y[m]); lw = logwis_vec(Qa[m], y[m])
    Qc = np.maximum.accumulate(np.clip(Qa[m], 0, 1e6), axis=1)
    return {'n': int(m.sum()), 'cov': float(c.mean()), 'wis': float(w.mean()), 'lwis': float(lw.mean()),
            'w90': float(np.mean(Qc[:, 20] - Qc[:, 2])),
            'pabove': float(np.mean(y[m] > Qc[:, 21])), 'pbelow': float(np.mean(y[m] < Qc[:, 1]))}


def boot(Qa, ph, B=10000, seed=11):
    m = (e.ph4 == ph).to_numpy()
    wa, ca = wis_vec(Qa[m], y[m]); wb, cb = wis_vec(Q0[m], y[m])
    df = pd.DataFrame({'season': e.season.to_numpy()[m], 'loc': e.location.to_numpy()[m],
                       'dw': wa - wb, 'dc': ca - cb})
    df['cl'] = df.season.astype(str) + '_' + df['loc']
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
    return {'point_dw': float(df.dw.mean()), 'point_dc': float(df.dc.mean()),
            'dw': [float(np.percentile(mw, 2.5)), float(np.percentile(mw, 97.5))],
            'dc': [float(np.percentile(mc, 2.5)), float(np.percentile(mc, 97.5))]}


R = {'orig': {ph: phase_stats(Q0, ph) for ph in ['turn_peak', 'post_peak', 'stable', 'turn_trough', 'shoulder']}}
for mode in ['scalar', 'two', 'quant', 'add_quant']:
    for g in [0.05, 0.15, 0.30]:
        Qa, sr = run(e, mode, g, track=True)
        tag = f'{mode}_{g}'
        R[tag] = {ph: phase_stats(Qa, ph) for ph in ['turn_peak', 'post_peak', 'stable', 'turn_trough', 'shoulder']}
        R[tag]['_srange'] = list(sr)
        print(tag, {ph: (round(R[tag][ph]['cov'], 3), round(R[tag][ph]['wis'], 1)) for ph in ['turn_peak', 'post_peak', 'stable']},
              's', R[tag]['_srange'], flush=True)

for tag in ['scalar_0.05', 'scalar_0.3', 'quant_0.3', 'add_quant_0.3']:
    mode, g = tag.rsplit('_', 1)
    Qa = run(e, mode, float(g))
    for ph in ['turn_peak', 'post_peak', 'stable']:
        R[f'boot_{tag}_{ph}'] = boot(Qa, ph)
        print('boot', tag, ph, R[f'boot_{tag}_{ph}'], flush=True)

json.dump(R, open(P('out/causal_aci_tables.json'), 'w'), indent=1, default=float)
print('saved')
