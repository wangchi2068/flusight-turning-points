"""Window length and horizon-specific bias estimates (Tables 6A-6C).

A. Calibration window: 14, 28 and 56 days, plus a separate shift per horizon.
B. Pre-peak failure by forecast horizon.
C. Bias estimates against the realised log error of the median.

All inputs come from out/rev.pkl, produced by rev_score.py. Output: out/sensitivity.json.
"""
from paths import P, F

import pandas as pd, numpy as np, json

REV = P('out/rev.pkl')
OUT = P('out/sensitivity.json')


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    R = {}

    # A. window length
    arms = [('orig', 'Original'), ('logshift14', '14-day'), ('logshift28', '28-day'),
            ('logshift', '56-day (main)'), ('logshift_h', 'Horizon-specific bh')]
    A = []
    for key, lab in arms:
        row = {'variant': lab}
        for ph, tag in [('turn_peak', 'peak'), ('post_peak', 'post')]:
            m = (e.ph4 == ph).to_numpy()
            row[f'{tag}_cov'] = float(e.loc[m, f'{key}_cov95'].mean())
            row[f'{tag}_wis'] = float(e.loc[m, f'{key}_wis'].mean())
        A.append(row)
    R['A_window'] = A

    # B. pre-peak by horizon
    pk = e[e.ph4 == 'turn_peak']
    B = []
    for h, g in pk.groupby('horizon'):
        B.append({'horizon': int(h), 'n': int(len(g)),
                  'raw_cov': float(g.orig_cov95.mean()),
                  'above_upper': float((g.y > g.q975).mean()),
                  'raw_wis': float(g.orig_wis.mean()),
                  'corr_cov': float(g.logshift_cov95.mean()),
                  'corr_wis': float(g.logshift_wis.mean()),
                  'median_b56': float(g.b56.median()),
                  'median_r': float((np.log1p(g.y) - g.med_log).median())})
    R['B_horizon'] = B

    # C. bias estimates against the realised log error
    r = np.log1p(pk.y) - pk.med_log
    C = []
    for col in ['b56', 'b28', 'b14']:
        b = pk[col]
        C.append({'window': col,
                  'mean_b': float(b.mean()),
                  'sd': float(b.std()),
                  'rmse': float(np.sqrt(((b - r) ** 2).mean())),
                  'corr': (None if b.nunique() <= 1
                           else float(np.corrcoef(b, r)[0, 1])),
                  'n': int(b.notna().sum())})
    R['C_bias'] = C
    R['peak_mean_r'] = float(r.mean())
    R['postpeak_median_b14'] = float(e.loc[e.ph4 == 'post_peak', 'b14'].median())
    R['postpeak_median_b56'] = float(e.loc[e.ph4 == 'post_peak', 'b56'].median())
    R['postpeak_sd_b14'] = float(e.loc[e.ph4 == 'post_peak', 'b14'].std())
    R['postpeak_sd_b56'] = float(e.loc[e.ph4 == 'post_peak', 'b56'].std())

    # D. per-season summary (Table 12B, including WIS fixed)
    S = []
    for s, gs in e.groupby('season'):
        pk_s = gs[gs.ph4 == 'turn_peak']
        pp_s = gs[gs.ph4 == 'post_peak']
        S.append({
            'season': int(s),
            'peak_n': int(len(pk_s)),
            'peak_wis_orig': float(pk_s.orig_wis.mean()),
            'peak_wis_fixed': float(pk_s.addshift_wis.mean()),
            'peak_wis_logshift': float(pk_s.logshift_wis.mean()),
            'peak_cov_orig': float(pk_s.orig_cov95.mean()),
            'peak_cov_logshift': float(pk_s.logshift_cov95.mean()),
            'post_n': int(len(pp_s)),
            'post_wis_orig': float(pp_s.orig_wis.mean()),
            'post_wis_logshift': float(pp_s.logshift_wis.mean()),
        })
    R['D_season'] = S

    json.dump(R, open(OUT, 'w'), indent=1)
    for row in A:
        print(f"{row['variant']:22s} peak {row['peak_cov']:.3f}/{row['peak_wis']:.1f}  "
              f"post {row['post_cov']:.3f}/{row['post_wis']:.1f}")
    for row in C:
        print(row['window'], round(row['mean_b'], 3), round(row['sd'], 3),
              round(row['rmse'], 3), row['corr'])
    print('saved', OUT)


if __name__ == '__main__':
    main()
