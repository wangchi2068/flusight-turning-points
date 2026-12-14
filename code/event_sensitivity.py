"""Event-definition sensitivity and the partial 2026-27 season.

1. Peaks detected with a 25% amplitude threshold and a 6-week minimum
   separation instead of 20% and 4 weeks. The causal log-location shift is
   rescored on the relabelled rows.
2. The 2026-27 season is partial and excluded from the main summaries; its
   pre-peak rows are reported on their own.

Output: out/event_sensitivity.json
"""
import json
import numpy as np, pandas as pd
from paths import P
from events import build_events

REV = P('out/rev.pkl')
TRUTH = P('hub/target-data/target-hospital-admissions.csv')
OUT = P('out/event_sensitivity.json')


def label_with_events(e, ev):
    """Attach the nearest event to each forecast and apply the phase rules."""
    e = e.drop(columns=[c for c in ['event_date', 'type'] if c in e.columns])
    m = e.merge(ev[['location', 'season', 'event_date', 'type']],
                on=['location', 'season'], how='inner')
    m['dist'] = (pd.to_datetime(m.target_end_date) - m.event_date).dt.days.abs() / 7
    key = ['model', 'reference_date', 'target_end_date', 'location', 'horizon']
    m = (m.sort_values(key + ['dist', 'type'], kind='stable')
          .drop_duplicates(key, keep='first'))
    lead = (m.event_date - m.reference_date).dt.days
    m['phase'] = np.select([(m.dist <= 1) & (lead >= 7), m.dist >= 4],
                           ['turn', 'stable'], default='shoulder')
    te = (m.target_end_date - m.event_date).dt.days
    re = (m.reference_date - m.event_date).dt.days
    ph4 = pd.Series(np.select(
        [m.phase.eq('turn'), (m.type.eq('peak')) & (te > 0) & (te <= 21) & (re >= -7),
         m.phase.eq('stable')],
        ['turn', 'post_peak', 'stable'], default='shoulder'), index=m.index)
    ph4[m.phase.eq('turn') & m.type.eq('trough')] = 'turn_trough'
    ph4[m.phase.eq('turn') & m.type.eq('peak')] = 'turn_peak'
    return m.assign(ph4=ph4)


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US')].copy()
    e['season'] = e.season.astype(int)
    truth = pd.read_csv(TRUTH, parse_dates=['date'])
    truth['location'] = truth.location.astype(str)
    ev = build_events(truth, prominence=0.25, distance=6)
    ev['season'] = ev.season.astype(int)

    R = {}
    alt = label_with_events(e[e.season < 2026].copy(), ev)
    pk = alt[alt.ph4 == 'turn_peak']; st = alt[alt.ph4 == 'stable']
    R['alt_events'] = {
        'prominence': 0.25, 'distance': 6, 'n_events': int(len(ev)),
        'peak_n': int(len(pk)),
        'peak_cov_orig': float(pk.orig_cov95.mean()),
        'peak_cov_shift': float(pk.logshift_cov95.mean()),
        'peak_wis_orig': float(pk.orig_wis.mean()),
        'peak_wis_shift': float(pk.logshift_wis.mean()),
        'stable_wis_orig': float(st.orig_wis.mean()),
        'stable_wis_shift': float(st.logshift_wis.mean()),
    }

    p26 = e[(e.season == 2026) & (e.ph4 == 'turn_peak')]
    R['season_2026_partial'] = {
        'peak_n': int(len(p26)),
        'peak_cov': float(p26.orig_cov95.mean()),
        'peak_wis': float(p26.orig_wis.mean()),
    }

    json.dump(R, open(OUT, 'w'), indent=1)
    print('alt events: n_peak', R['alt_events']['peak_n'],
          f"cov {R['alt_events']['peak_cov_orig']:.3f} -> {R['alt_events']['peak_cov_shift']:.3f}",
          f"peak WIS {R['alt_events']['peak_wis_orig']:.1f} -> {R['alt_events']['peak_wis_shift']:.1f}",
          f"stable {R['alt_events']['stable_wis_orig']:.1f} -> {R['alt_events']['stable_wis_shift']:.1f}")
    print('2026 partial: n', R['season_2026_partial']['peak_n'],
          f"cov {R['season_2026_partial']['peak_cov']:.3f}",
          f"WIS {R['season_2026_partial']['peak_wis']:.1f}")


if __name__ == '__main__':
    main()
