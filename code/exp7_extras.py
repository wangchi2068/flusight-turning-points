"""Additional reviewer-requested checks: event-definition sensitivity (m1), per-horizon b (m2),
off-season effect (m3), and missing-truth rows (m4)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scoring_table import causal_b56
import numpy as np
import pandas as pd

from revlib import *  # noqa: F401,F403
from events import build_events
from hub_io import read_truth, season_of

RES = REPO / 'results' / 'revision'
e = ensemble_panel()
n = len(e)

# m4: missing truth rows in the ensemble submission files (3 seasons, subnational)
F = pd.read_parquet(P('out/forecasts_all.parquet'), filters=[('model', '=', 'FluSight-ensemble')],
                    columns=['reference_date', 'target_end_date', 'location', 'horizon'])
truth_raw = read_truth(HUB)
truth = truth_raw.rename(columns={'date': 'target_end_date', 'value': 'y'})
t = truth[['target_end_date', 'location', 'y']]
m = F.merge(t, on=['target_end_date', 'location'], how='left')
m['season'] = season_of(m.target_end_date)
m3 = m[m.season.isin(SEASONS) & (m.location != 'US')]
miss = int(m3.y.isna().sum())
miss_rows = m3[m3.y.isna()][['reference_date', 'target_end_date', 'location', 'horizon']]

# m2: per-horizon b (bh) in the focal rule
# Fit within each horizon using the original 56-day, six-residual rule.
ee = e.copy()
ee['bh'] = 0.0
for _, group in ee.groupby('horizon'):
    ee.loc[group.index, 'bh'] = np.clip(causal_b56(group), -1.5, 1.5)
Q0 = ee[QC].to_numpy(float)
y = ee.y.to_numpy(float)
Qt, on = apply_spec(ee, Q0, **TABLE12['ed_accel_upper'])
Qt_h, on_h = apply_spec(ee, Q0, gate_kind='ed_accel', ramp='lin2t1', bpos=True, bcol='bh')
w0 = score_rows(Q0, y)['wis']
w_f = score_rows(Qt, y)['wis']
w_h = score_rows(Qt_h, y)['wis']
m2 = {'focal_mean_delta': float((w_f - w0).mean()), 'per_horizon_b_mean_delta': float((w_h - w0).mean()),
      'focal_trigger_rate': float(on.mean()), 'per_horizon_b_trigger_rate': float(on_h.mean())}

# m3: off-season (June-September reference dates) trigger rate and WIS change
months = e.reference_date.dt.month.to_numpy()


def period_scores(mask):
    triggered = mask & on
    delta = w_f - w0
    return dict(n=int(mask.sum()), n_triggered=int(triggered.sum()),
                trigger_rate=float(on[mask].mean()) if mask.any() else None,
                original_wis=float(w0[mask].mean()) if mask.any() else None,
                focal_wis=float(w_f[mask].mean()) if mask.any() else None,
                mean_delta=float(delta[mask].mean()) if mask.any() else None,
                sum_delta=float(delta[mask].sum()) if mask.any() else None,
                triggered_mean_delta=float(delta[triggered].mean()) if triggered.any() else None)


off = np.isin(months, [6, 7, 8, 9])
m3 = {}
for period, mask in [('offseason', off), ('onseason', ~off), ('onset', np.isin(months, [10, 11]))]:
    for key, value in period_scores(mask).items():
        name = 'n_' + period + key[1:] if key in ('n', 'n_triggered') else period + '_' + key
        m3[name] = value
m3['onset_reference_months'] = [10, 11]
m3['by_reference_month'] = {str(i): period_scores(months == i) for i in range(1, 13)}

# m1: event-definition sensitivity grid (pre-peak coverage of the ensemble, 3 seasons, subnational)
# coverage needs the 95% interval bounds; recompute with ensemble quantiles
ev_rows = []
for prom in [0.10, 0.15, 0.20, 0.25, 0.30]:
    for dist in [2, 4, 6]:
        ev = build_events(truth_raw.assign(location=truth_raw.location.astype(str)), prominence=prom, distance=dist)
        ev['event_date'] = pd.to_datetime(ev['event_date'])
        ev['season'] = season_of(ev.event_date).astype('int16')
        ev = ev[ev.season.isin(SEASONS) & (ev.location != 'US')]
        cols = ['reference_date', 'target_end_date', 'location', 'season', 'y', QC[1], QC[21]]
        mm = e[cols].merge(ev[['location', 'season', 'event_date', 'type']], on=['location', 'season'], how='inner')
        mm['dist_w'] = (mm.target_end_date - mm.event_date).dt.days.abs() / 7
        mm = mm.sort_values(['reference_date', 'target_end_date', 'location', 'dist_w', 'type'], kind='stable')
        mm = mm.drop_duplicates(['reference_date', 'target_end_date', 'location'], keep='first')
        lead = (mm.event_date - mm.reference_date).dt.days
        pre = mm[(mm.dist_w <= 1) & (lead >= 7) & (mm.type == 'peak')]
        cov = float(((pre[QC[1]] <= pre.y) & (pre.y <= pre[QC[21]])).mean()) if len(pre) else None
        ev_rows.append({'prominence': prom, 'distance': dist, 'n_events': int(len(ev)),
                        'n_prepeak': int(len(pre)), 'prepeak_cov95': cov})

out = {'m1_event_grid': ev_rows, 'm2_per_horizon_b': m2, 'm3_offseason': m3,
       'm4_missing_truth_ensemble_rows': miss,
       'm4_missing_truth_rows': miss_rows.astype(str).to_dict(orient='records')}
(RES / 'exp7_extras.json').write_text(json.dumps(out, indent=1, allow_nan=False))
pd.DataFrame(ev_rows).to_csv(RES / 'exp7_event_grid.csv', index=False)
print(json.dumps(out, indent=1, allow_nan=False))
