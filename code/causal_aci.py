"""Causal online scale adaptation and unanchored additive quantile baseline.

One pass along reference_date. At origin t a forecast may use only outcomes
whose target week is at least one week old (target_end_date + 7 <= t), the same
availability rule as the bias windows. No phase slicing and no state reset:
phases are used only when the scored rows are aggregated afterwards.
"""
from paths import P

import pandas as pd, numpy as np, json

LEV = np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC = [f"q{int(round(l*1000)):03d}" for l in LEV]
I = {round(l, 4): i for i, l in enumerate(LEV)}

def wis_vec(Q, y):
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    mm = Q[:, 11]; w = np.zeros(len(Q)); pb = np.zeros(len(Q)); pa = np.zeros(len(Q)); K = 0
    for lo in LEV:
        if lo >= 0.5: break
        hi = round(1 - lo, 4)
        if hi not in I: continue
        l = Q[:, I[lo]]; u = Q[:, I[hi]]; a = 2 * lo
        w += (a / 2) * (u - l); pb += np.where(y < l, l - y, 0); pa += np.where(y > u, y - u, 0); K += 1
    den = K + 0.5
    return (0.5 * np.abs(y - mm) + w + pb + pa) / den, ((Q[:, I[0.025]] <= y) & (y <= Q[:, I[0.975]])).astype(float)

def logwis_vec(Q, y):
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1); L = np.log1p(Q); yl = np.log1p(y); mm = L[:, 11]
    w = np.zeros(len(Q)); pb = np.zeros(len(Q)); pa = np.zeros(len(Q)); K = 0
    for lo in LEV:
        if lo >= 0.5: break
        hi = round(1 - lo, 4)
        if hi not in I: continue
        l = L[:, I[lo]]; u = L[:, I[hi]]; a = 2 * lo
        w += (a / 2) * (u - l); pb += np.where(yl < l, l - yl, 0); pa += np.where(yl > u, yl - u, 0); K += 1
    den = K + 0.5
    return (0.5 * np.abs(yl - mm) + w + pb + pa) / den

def run(e, mode, gamma, clip=(0.5, 3.0), track=False):
    # caller supplies e already sorted by reference_date, location, horizon
    Q = e[QC].to_numpy(float); y = e.y.to_numpy(float); med = e['median'].to_numpy(float)
    times = e.reference_date.to_numpy()
    tgt = pd.to_datetime(e.target_end_date).to_numpy()
    locs = e.location.to_numpy(); hs = e.horizon.to_numpy(int)
    Qa = np.empty_like(Q)
    lo_s, hi_s = np.inf, -np.inf
    state = {}
    pending = {}
    for i in range(len(e)):
        t = times[i]; loc = locs[i]; h = hs[i]; key = (loc, 0) if mode == 'shared' else (loc, h)
        if key not in state:
            if mode in ('scalar', 'shared'): state[key] = 1.0
            elif mode == 'two': state[key] = [1.0, 1.0]
            elif mode == 'add_quant': state[key] = np.zeros(23)
            else: state[key] = np.ones(23)
        lst = pending.get(key)
        if lst:
            j = 0
            while j < len(lst) and lst[j][0] <= t:
                er = lst[j][1]
                if mode in ('scalar', 'shared'):
                    state[key] = float(np.clip(state[key] * np.exp(gamma * (er - 0.05)), clip[0], clip[1]))
                elif mode == 'two':
                    up, lo = er
                    state[key][0] = float(np.clip(state[key][0] * np.exp(gamma * (up - 0.025)), clip[0], clip[1]))
                    state[key][1] = float(np.clip(state[key][1] * np.exp(gamma * (lo - 0.025)), clip[0], clip[1]))
                elif mode == 'add_quant':
                    # er[tau] = I(y > q'_tau) - (1 - tau); clips log shift to [-1.5, 1.5]
                    state[key] = np.clip(state[key] + gamma * er, -1.5, 1.5)
                else:
                    state[key] = np.clip(state[key] * np.exp(gamma * (er - np.where(LEV < 0.5, LEV, 1 - LEV))), clip[0], clip[1])
                j += 1
            if j: del lst[:j]
        v = np.atleast_1d(state[key])
        if mode == 'quant': v = np.delete(v, 11)   # the median slot is never scaled
        lo_s = min(lo_s, float(v.min())); hi_s = max(hi_s, float(v.max()))
        # Rows whose median is zero have no centre to scale around; skip both
        # scaling and state update for scale-around-median modes (consistent with rev_score.py).
        flat = (med[i] <= 0) and (mode != 'add_quant')
        if flat:
            Qa[i] = Q[i]
            continue
        if mode in ('scalar', 'shared'):
            q = np.maximum.accumulate(np.clip(med[i] + state[key] * (Q[i] - med[i]), 0, 1e6)); Qa[i] = q
            er = 0.0 if (q[I[0.025]] <= y[i] <= q[I[0.975]]) else 1.0
        elif mode == 'two':
            su, sl = state[key]
            sc = np.where(Q[i] >= med[i], su, sl)
            q = np.maximum.accumulate(np.clip(med[i] + sc * (Q[i] - med[i]), 0, 1e6)); Qa[i] = q
            er = (1.0 if y[i] > q[I[0.975]] else 0.0, 1.0 if y[i] < q[I[0.025]] else 0.0)
        elif mode == 'add_quant':
            q = np.maximum.accumulate(np.clip(np.expm1(np.log1p(Q[i]) + state[key]), 0, 1e6)); Qa[i] = q
            er = (y[i] > q).astype(float) - (1.0 - LEV)
        else:
            q = np.maximum.accumulate(np.clip(med[i] + state[key] * (Q[i] - med[i]), 0, 1e6)); Qa[i] = q
            eu = (y[i] > q).astype(float); el = (y[i] < q).astype(float)
            er = np.where(LEV < 0.5, el, eu)
        if mode != 'shared' or h == 0:
            avail = tgt[i] + np.timedelta64(7, 'D')
            pending.setdefault(key, []).append((avail, er))
    return (Qa, (float(lo_s), float(hi_s))) if track else Qa

def summarize(e, Qa):
    y = e.y.to_numpy(float); Q0 = e[QC].to_numpy(float)
    w, c = wis_vec(Qa, y); w0, c0 = wis_vec(Q0, y)
    lw = logwis_vec(Qa, y); lw0 = logwis_vec(Q0, y)
    out = {'n': len(e), 'wis': float(w.mean()), 'cov': float(c.mean()),
           'lwis': float(lw.mean()), 'wis0': float(w0.mean()), 'cov0': float(c0.mean()), 'lwis0': float(lw0.mean()),
           'd_wis': float((w - w0).mean()), 'd_cov': float((c - c0).mean())}
    Qc = np.maximum.accumulate(np.clip(Qa, 0, 1e6), axis=1)
    out['pabove'] = float(np.mean(y > Qc[:, I[0.975]])); out['pbelow'] = float(np.mean(y < Qc[:, I[0.025]]))
    out['w90'] = float(np.mean(Qc[:, I[0.95]] - Qc[:, I[0.05]]))
    for ph in ['turn_peak','post_peak','turn_trough','stable','shoulder']:
        msk = (e.ph4 == ph).to_numpy()
        if msk.sum() == 0: continue
        out[ph] = {'n': int(msk.sum()), 'wis': float(w[msk].mean()), 'cov': float(c[msk].mean()),
                   'lwis': float(lw[msk].mean()),
                   'd_wis': float((w[msk]-w0[msk]).mean()), 'd_cov': float((c[msk]-c0[msk]).mean())}
    return out

if __name__ == '__main__':
    d = pd.read_pickle(P('out/rev.pkl'))
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    e['reference_date'] = pd.to_datetime(e.reference_date)
    e = e.sort_values(['reference_date','location','horizon']).reset_index(drop=True)
    res = {}
    for mode in ['scalar','two','quant','add_quant']:
        for g in [0.05, 0.15, 0.30]:
            Qa, sr = run(e, mode, g, track=True)
            res[f'{mode}_{g}'] = summarize(e, Qa); res[f'{mode}_{g}']['srange'] = list(sr)
            r = res[f'{mode}_{g}']
            print(mode, g, f"peak {r['turn_peak']['cov']:.3f}/{r['turn_peak']['wis']:.1f}",
                  f"post {r['post_peak']['cov']:.3f}/{r['post_peak']['wis']:.1f}",
                  f"stable {r['stable']['cov']:.3f}/{r['stable']['wis']:.1f}",
                  f"overall {r['cov']:.3f}/{r['wis']:.1f}", flush=True)
    json.dump(res, open(P('out/causal_aci.json'),'w'), indent=1, default=float)
    shared = {}
    for g in [0.05, 0.15, 0.30]:
        Qa, sr = run(e, 'shared', g, track=True)
        shared[f'shared_{g}'] = summarize(e, Qa); shared[f'shared_{g}']['srange'] = list(sr)
        r = shared[f'shared_{g}']
        print('shared', g, f"peak {r['turn_peak']['cov']:.3f}/{r['turn_peak']['wis']:.1f}",
              f"post {r['post_peak']['cov']:.3f}/{r['post_peak']['wis']:.1f}", flush=True)
    json.dump(shared, open(P('out/causal_aci_shared.json'),'w'), indent=1, default=float)
