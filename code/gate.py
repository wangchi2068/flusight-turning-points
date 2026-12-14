"""Growth gate: one-parameter rule that applies the log-location shift only
while the epidemic is accelerating.

Signal g0 is the week-on-week log growth of the latest observed admissions at
the forecast origin, so it is visible in real time. The gate compares g0 with a
threshold tau and uses the causally estimated log-location shift (b56) when it
fires. tau is selected on the same sample that is scored, which makes the
in-sample number an optimistic bound; the leave-one-season-out (LOSO) test is
the honest comparison.

Outputs
  out/gate.json          strategy table, per-season table, bootstrap interval, LOSO
"""
import pandas as pd, numpy as np, json

REV = '/workspace/study/out/rev.pkl'
TRUTH = '/workspace/study/hub/target-data/target-hospital-admissions.csv'
OUT = '/workspace/study/out/gate.json'

TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
PHASES = ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']


def load():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    truth = pd.read_csv(TRUTH)
    truth['date'] = pd.to_datetime(truth['date'])
    truth['location'] = truth['location'].astype(str)
    truth = (truth[['date', 'location', 'value']]
             .drop_duplicates(['date', 'location'])
             .sort_values(['location', 'date']))
    truth['l'] = np.log1p(truth.value)
    truth['g0'] = truth.groupby('location')['l'].diff()
    e['reference_date'] = pd.to_datetime(e.reference_date)
    e = e.merge(truth[['date', 'location', 'g0']],
                left_on=['reference_date', 'location'],
                right_on=['date', 'location'], how='left')
    if e.g0.isna().any():
        raise SystemExit(f'{int(e.g0.isna().sum())} rows without a growth signal')
    return e


def gated(e, tau):
    """WIS row by row: shifted when g0 > tau, original otherwise."""
    return np.where(e.g0.to_numpy() > tau,
                    e.logshift_wis.to_numpy(), e.orig_wis.to_numpy())


def boot_delta(e, tau, B=2000, seed=42):
    """Cluster bootstrap by (season, location) for the mean paired difference.

    The seed is fixed so the interval is exactly reproducible; with 2,000 draws
    the 95% limits move by about 0.1 WIS under a different seed.
    """
    df = pd.DataFrame({'season': e.season.to_numpy(), 'loc': e.location.to_numpy(),
                       'd': gated(e, tau) - e.orig_wis.to_numpy()})
    df['cl'] = df.season.astype(str) + '_' + df.loc[:, 'loc']
    cl = df.cl.unique()
    idx = {c: np.where(df.cl.to_numpy() == c)[0] for c in cl}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pick = rng.choice(cl, len(cl), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        draws.append(df.d.iloc[ii].mean())
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    e = load()
    R = {'n': int(len(e)), 'orig_wis': float(e.orig_wis.mean()), 'taus': TAUS}

    # strategy table: unconditional shift and the three reported thresholds
    strat = {'unconditional': float(e.logshift_wis.mean())}
    for tau in [0.15, 0.20, 0.30]:
        strat[f'gate_{tau}'] = float(gated(e, tau).mean())
    R['strategies'] = strat

    R['by_tau'] = {str(t): float(gated(e, t).mean()) for t in TAUS}

    # per-phase differences and trigger rate at the reported thresholds
    phase = {}
    for tau in [0.15, 0.20, 0.30]:
        d = gated(e, tau) - e.orig_wis.to_numpy()
        phase[str(tau)] = {ph: float(d[(e.ph4 == ph).to_numpy()].mean()) for ph in PHASES}
        phase[str(tau)]['trigger'] = float((e.g0 > tau).mean())
    R['phase_delta'] = phase

    # recall and precision of the peak label at tau = 0.20
    u = e.g0 > 0.20
    pk = e.ph4 == 'turn_peak'
    R['peak_rule'] = {'tau': 0.20,
                      'recall': float((u & pk).sum() / pk.sum()),
                      'precision': float((u & pk).sum() / u.sum())}

    # per-season table at tau = 0.20
    per = {}
    for s in sorted(e.season.unique()):
        sub = e[e.season == s]
        per[str(int(s))] = {'orig': float(sub.orig_wis.mean()),
                            'gated': float(gated(sub, 0.20).mean()),
                            'delta': float((gated(sub, 0.20) - sub.orig_wis.to_numpy()).mean()),
                            'trigger': float((sub.g0 > 0.20).mean())}
    R['by_season'] = per
    R['pooled_delta_ci'] = boot_delta(e, 0.20)

    # leave-one-season-out: tau chosen on the other two seasons
    loso = {}
    for s in sorted(e.season.unique()):
        tr = e[e.season != s]
        te = e[e.season == s]
        tau = min(TAUS, key=lambda t: gated(tr, t).mean())
        loso[str(int(s))] = {'tau_star': tau,
                             'delta': float((gated(te, tau) - te.orig_wis.to_numpy()).mean()),
                             'gated': float(gated(te, tau).mean()),
                             'trigger': float((te.g0 > tau).mean())}
    R['loso'] = loso

    json.dump(R, open(OUT, 'w'), indent=1)
    print(f"pooled {R['orig_wis']:.1f} -> tau=0.20 {strat['gate_0.2']:.1f} "
          f"({100*(strat['gate_0.2']/R['orig_wis']-1):+.1f}%)")
    print('per-season delta', {k: round(v['delta'], 1) for k, v in per.items()})
    print('LOSO', {k: (v['tau_star'], round(v['delta'], 1)) for k, v in loso.items()})
    print('ci', [round(x, 1) for x in R['pooled_delta_ci']], '->', OUT)


if __name__ == '__main__':
    main()
