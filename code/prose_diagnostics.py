"""Reproduce every in-text diagnostic share and control cited outside main tables.

Computes and saves out/prose_diagnostics.json:
  1. WIS 4-component shares (width, underprediction, overprediction, median) by phase
     on both count and log(1+count) scales for original and log-location-shifted forecasts.
  2. Post-peak directional failure shares (below lower bound, overprediction share).
  3. Fig. 6 target-week log-growth stratification (n, 95% coverage, above-upper share),
     including the steep-rise (>0.15) subset excluding pre-peak turning points.
  4. Phase precedence overlap check verifying rows matching both turn_peak (lead >= 7d)
     and post_peak rules (te in (0, 21] and re >= -7) occur strictly at h=2, d=+1 (n=156).
"""
import json
import numpy as np
import pandas as pd
from paths import P

LEV = np.array([
    0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99,
])
QC = [f"q{int(round(l * 1000)):03d}" for l in LEV]
I_MAP = {round(l, 4): i for i, l in enumerate(LEV)}


def decompose_wis(Q, y, scale='count'):
    """Return WIS component means, shares, and 95% tail-miss rates."""
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    if scale == 'log':
        Q_s = np.log1p(Q)
        y_s = np.log1p(y)
    else:
        Q_s = Q
        y_s = y
    med = Q_s[:, I_MAP[0.5]]
    width = np.zeros(len(Q))
    below = np.zeros(len(Q))  # observation below lower bound -> overprediction
    above = np.zeros(len(Q))  # observation above upper bound -> underprediction
    K = 0
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1.0 - lo, 4)
        l = Q_s[:, I_MAP[lo]]
        u = Q_s[:, I_MAP[hi]]
        a = 2.0 * lo
        width += (a / 2.0) * (u - l)
        below += np.where(y_s < l, l - y_s, 0.0)
        above += np.where(y_s > u, y_s - u, 0.0)
        K += 1
    den = K + 0.5
    med_term = 0.5 * np.abs(y_s - med)
    tot = (width + below + above + med_term) / den
    tot_sum = float(tot.sum())
    l95 = Q[:, I_MAP[0.025]]
    u95 = Q[:, I_MAP[0.975]]
    return {
        'n': int(len(y)),
        'wis': float(tot.mean()),
        'cov95': float(((l95 <= y) & (y <= u95)).mean()),
        'above_upper95': float((y > u95).mean()),
        'below_lower95': float((y < l95).mean()),
        'share_width': float((width.sum() / den) / tot_sum),
        'share_underpred_above': float((above.sum() / den) / tot_sum),
        'share_overpred_below': float((below.sum() / den) / tot_sum),
        'share_median': float((med_term.sum() / den) / tot_sum),
    }


def main():
    rev = pd.read_pickle(P('out/rev.pkl'))
    e = rev[(rev.model == 'FluSight-ensemble') & (rev.location != 'US') & (rev.season < 2026)].copy()
    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    b56 = e['b56'].to_numpy(float)
    Q_ls = np.expm1(np.log1p(Q0) + b56[:, None])

    R = {}
    # 1. WIS component shares by phase (orig vs logshift, count vs log)
    comp = {}
    for ph in ['turn_peak', 'post_peak', 'turn_trough', 'stable']:
        msk = (e.ph4 == ph).to_numpy()
        comp[ph] = {
            'orig_count': decompose_wis(Q0[msk], Y[msk], 'count'),
            'logshift_count': decompose_wis(Q_ls[msk], Y[msk], 'count'),
            'orig_log': decompose_wis(Q0[msk], Y[msk], 'log'),
            'logshift_log': decompose_wis(Q_ls[msk], Y[msk], 'log'),
        }
    R['wis_component_shares'] = comp

    # 2. Fig. 6 target-week log growth bins
    truth = pd.read_csv(P('hub/target-data/target-hospital-admissions.csv'), parse_dates=['date'])
    truth['location'] = truth.location.astype(str)
    truth = truth[['date', 'location', 'value']].drop_duplicates(['date', 'location']).sort_values(['location', 'date'])
    truth['gw'] = np.log1p(truth['value']) - np.log1p(truth.groupby('location')['value'].shift(1))
    e2 = e.merge(
        truth[['date', 'location', 'gw']].rename(columns={'date': 'target_end_date'}),
        on=['target_end_date', 'location'],
        how='left',
    )
    e2['gbin'] = pd.cut(
        e2['gw'], [-9, -0.15, -0.05, 0.05, 0.15, 9],
        labels=['<-0.15', '-0.15~-0.05', '-0.05~0.05', '0.05~0.15', '>0.15'],
    )
    fig6 = {}
    for b, grp in e2.groupby('gbin', observed=True):
        fig6[str(b)] = {
            'n': int(len(grp)),
            'cov95': float(grp['orig_cov95'].mean()),
            'above_upper95': float((grp['y'] > grp['q975']).mean()),
        }
    steep_excl = e2[(e2['gbin'] == '>0.15') & (e2['ph4'] != 'turn_peak')]
    R['fig6_target_week_growth'] = {
        'bins': fig6,
        'steep_excluding_turn_peak': {
            'n': int(len(steep_excl)),
            'cov95': float(steep_excl['orig_cov95'].mean()),
            'above_upper95': float((steep_excl['y'] > steep_excl['q975']).mean()),
        },
    }

    # 3. Phase precedence overlap check (turn_peak vs post_peak rule intersection)
    te = (e['target_end_date'] - e['event_date']).dt.days
    re_days = (e['reference_date'] - e['event_date']).dt.days
    both = e[(e['phase'] == 'turn') & (e['type'] == 'peak') & (te > 0) & (te <= 21) & (re_days >= -7)]
    R['phase_overlap_check'] = {
        'n': int(len(both)),
        'horizons': {int(k): int(v) for k, v in both['horizon'].value_counts().items()},
        'd_days': {int(k): int(v) for k, v in (both['target_end_date'] - both['event_date']).dt.days.value_counts().items()},
        'assigned_ph4': {str(k): int(v) for k, v in both['ph4'].value_counts().items()},
    }

    out_path = P('out/prose_diagnostics.json')
    json.dump(R, open(out_path, 'w'), indent=1)
    print('saved', out_path)
    print('turn_peak orig shares:', {k: round(100 * comp['turn_peak']['orig_count'][k], 1)
          for k in ('share_underpred_above', 'share_width', 'share_overpred_below', 'share_median')})
    print('post_peak logshift below95:', round(100 * comp['post_peak']['logshift_count']['below_lower95'], 1),
          'count over:', round(100 * comp['post_peak']['orig_count']['share_overpred_below'], 1),
          '->', round(100 * comp['post_peak']['logshift_count']['share_overpred_below'], 1),
          '| log over:', round(100 * comp['post_peak']['orig_log']['share_overpred_below'], 1),
          '->', round(100 * comp['post_peak']['logshift_log']['share_overpred_below'], 1))
    print('fig6 steep excl turn_peak:', R['fig6_target_week_growth']['steep_excluding_turn_peak'])
    print('phase overlap check:', R['phase_overlap_check'])


if __name__ == '__main__':
    main()
