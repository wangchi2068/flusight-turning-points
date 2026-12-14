"""US national series, reported separately from the 52-jurisdiction panel.

The national series carries 44.8% of total WIS and turns at its own dates, so it
is scored on its own peak labels rather than pooled with the panel. Output:
out/us_series.json.
"""
import pandas as pd, numpy as np, json

REV = '/workspace/study/out/rev.pkl'
OUT = '/workspace/study/out/us_series.json'


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location == 'US') & (d.season < 2026)].copy()
    R = {'n': int(len(e)), 'seasons': sorted(int(s) for s in e.season.unique())}

    for ph in ['turn_peak', 'post_peak', 'stable', 'shoulder']:
        g = e[e.ph4 == ph]
        if not len(g):
            continue
        R[ph] = {'n': int(len(g)),
                 'cov': float(g.orig_cov95.mean()),
                 'wis': float(g.orig_wis.mean()),
                 'cov_shift': float(g.logshift_cov95.mean()),
                 'wis_shift': float(g.logshift_wis.mean()),
                 'above_upper': float((g.y > g.q975).mean()),
                 'below_lower': float((g.y < g.q025).mean())}

    R['pooled'] = {'wis': float(e.orig_wis.mean()), 'cov': float(e.orig_cov95.mean())}

    json.dump(R, open(OUT, 'w'), indent=1)
    pk = R.get('turn_peak', {})
    print(f"US n={R['n']} peak n={pk.get('n')} cov={pk.get('cov'):.3f} "
          f"WIS {pk.get('wis'):.0f} -> {pk.get('wis_shift'):.0f} "
          f"(cov {pk.get('cov_shift'):.3f})")
    print('saved', OUT)


if __name__ == '__main__':
    main()
