"""Tables and bootstrap intervals for the causal online scale update."""
from paths import P, F

import pandas as pd, numpy as np, json
src = open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'causal_aci.py')).read().split("if __name__")[0]
exec(src)

d = pd.read_pickle(P('out/rev.pkl'))
e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
e['reference_date'] = pd.to_datetime(e.reference_date)
e = e.sort_values(['reference_date', 'location', 'horizon']).reset_index(drop=True)
y = e.y.to_numpy(float); Q0 = e[QC].to_numpy(float)
w0, c0 = wis_vec(Q0, y); lw0 = logwis_vec(Q0, y)

def phase_stats(Qa, ph):
    m = (e.ph4 == ph).to_numpy()
    w, c = wis_vec(Qa[m], y[m]); lw = logwis_vec(Qa[m], y[m])
    Qc = np.maximum.accumulate(np.clip(Qa[m], 0, 1e6), axis=1)
    return {'n': int(m.sum()), 'cov': float(c.mean()), 'wis': float(w.mean()), 'lwis': float(lw.mean()),
            'w90': float(np.mean(Qc[:, I[0.95]] - Qc[:, I[0.05]])),
            'pabove': float(np.mean(y[m] > Qc[:, I[0.975]])), 'pbelow': float(np.mean(y[m] < Qc[:, I[0.025]]))}

R = {'orig': {ph: phase_stats(Q0, ph) for ph in ['turn_peak', 'post_peak', 'stable', 'turn_trough', 'shoulder']}}
for mode in ['scalar', 'two', 'quant']:
    for g in [0.05, 0.15, 0.30]:
        Qa, sr = run(e, mode, g, track=True)
        tag = f'{mode}_{g}'
        R[tag] = {ph: phase_stats(Qa, ph) for ph in ['turn_peak', 'post_peak', 'stable', 'turn_trough', 'shoulder']}
        R[tag]['_srange'] = list(sr)
        print(tag, {ph: (round(R[tag][ph]['cov'], 3), round(R[tag][ph]['wis'], 1)) for ph in ['turn_peak', 'post_peak', 'stable']},
              's', R[tag]['_srange'], flush=True)

# bootstrap the paired differences for the scalar arm at two speeds
def boot(Qa, tag, ph, B=2000, seed=11):
    m = (e.ph4 == ph).to_numpy()
    wa, ca = wis_vec(Qa[m], y[m]); wb, cb = wis_vec(Q0[m], y[m])
    df = pd.DataFrame({'season': e.season.to_numpy()[m], 'loc': e.location.to_numpy()[m],
                       'dw': wa - wb, 'dc': ca - cb})
    df['cl'] = df.season.astype(str) + '_' + df['loc']
    cl = df.cl.unique(); rng = np.random.default_rng(seed)
    idx = {c: np.where(df.cl.to_numpy() == c)[0] for c in cl}
    out = {'point_dw': float(df.dw.mean()), 'point_dc': float(df.dc.mean())}
    for col in ['dw', 'dc']:
        v = df[col].to_numpy(); Bs = []
        for _ in range(B):
            pick = rng.choice(cl, len(cl), replace=True)
            ii = np.concatenate([idx[c] for c in pick]); Bs.append(v[ii].mean())
        out[col] = [float(np.percentile(Bs, 2.5)), float(np.percentile(Bs, 97.5))]
    return out

for tag in ['scalar_0.05', 'scalar_0.3', 'quant_0.3']:
    mode, g = tag.split('_'); Qa = run(e, mode, float(g))
    for ph in ['turn_peak', 'post_peak', 'stable']:
        R[f'boot_{tag}_{ph}'] = boot(Qa, tag, ph)
        print('boot', tag, ph, R[f'boot_{tag}_{ph}'], flush=True)

json.dump(R, open(P('out/causal_aci_tables.json'), 'w'), indent=1, default=float)
print('saved')
