"""Compact scoring table for every model: forecasts + truth + event labels + causal signals.

    python3 code/build_scoring_table.py HUB_DIR OUT_DIR

Input : OUT_DIR/forecasts_all.parquet (build_forecast_table.py) and the hub target data.
Output: OUT_DIR/scoring_table.parquet, OUT_DIR/scoring_per_model.csv

The row logic is the authors' pipeline (pass1 -> events -> phase -> rev_prep ->
rev_score), applied identically to every model:
  1. attach the final hospital-admission truth y at target_end_date; rows without truth are dropped;
  2. attach the nearest peak/trough of the same location and target season
     (ties: peak before trough) and derive the phase labels (turn / shoulder / stable -> ph4);
  3. b56 = median log1p residual (y vs the model's own median) over the model's rows of the same
     location whose target week lies in [reference_date - 56 d, reference_date), at least 6 rows
     (else 0), clipped to [-1.5, 1.5]; computed before the quantile filter, like the authors;
  4. rows whose largest quantile exceeds 1e6 are dropped;
  5. ED (ged0, ged1) and hospital (g0, g1) log-growth signals from completed weeks only
     (growth between t-7 and t-14, and t-14 and t-21 relative to the reference date).
The US national series is kept (location == 'US'); the authors' main panel excludes it.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from events import build_events
from hub_io import QC, HubDataError, read_ed, read_truth, require_file, season_of
from scoring_core import wis_cov


def causal_b56(df, window=56, min_n=6):
    """df sorted arbitrarily; returns b56 array aligned with df.index (0 where < min_n residuals)."""
    b = np.zeros(len(df))
    tgt_all = df.target_end_date.values.astype('datetime64[D]').astype(np.int64)
    ref_all = df.reference_date.values.astype('datetime64[D]').astype(np.int64)
    r_all = df['r'].to_numpy(float)
    codes, _ = pd.factorize(df['model'].astype(str) + '|' + df['location'].astype(str))
    order = np.lexsort((tgt_all, codes))
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    for idx in np.split(order, bounds):
        t = tgt_all[idx]
        rr = r_all[idx]
        refs = ref_all[idx]
        for r0 in np.unique(refs):
            lo = np.searchsorted(t, r0 - window, 'left')
            hi = np.searchsorted(t, r0, 'left')
            if hi - lo >= min_n:
                v = np.nanmedian(rr[lo:hi])
                v = 0.0 if not np.isfinite(v) else float(v)
            else:
                v = 0.0
            b[idx[refs == r0]] = v
    return b


def growth_table(series, transform):
    """Lagged log-growth: g0 = l(t-7) - l(t-14), g1 = l(t-14) - l(t-21) at reference date t
    (row-based shifts on the weekly series, as in the authors' code)."""
    s = series[['date', 'location', 'value']].copy().sort_values(['location', 'date'])
    s['l'] = transform(s['value'])
    s['gr'] = s.groupby('location')['l'].diff()
    s['g0'] = s.groupby('location')['gr'].shift(1)
    s['g1'] = s.groupby('location')['gr'].shift(2)
    return s[['date', 'location', 'g0', 'g1']].rename(columns={'date': 'reference_date'})


def label_and_score(F, hub):
    """Forecast table (build_forecast_table schema) -> (scoring frame, drop counts)."""
    t0 = time.time()
    print('forecast rows', len(F), 'models', F.model.nunique(), flush=True)

    n_forecast_rows = len(F)
    truth = read_truth(hub)
    t = truth.rename(columns={'date': 'target_end_date', 'value': 'y'})
    F = F.merge(t, on=['target_end_date', 'location'], how='left')
    n_no_truth = int(F.y.isna().sum())
    F = F.dropna(subset=['y']).copy()
    n_with_truth = len(F)
    F['season'] = season_of(F.target_end_date).astype('int16')

    ev = build_events(truth.assign(location=truth.location.astype(str)), prominence=0.20, distance=4)
    ev['event_date'] = pd.to_datetime(ev['event_date'])
    ev['season'] = season_of(ev.event_date).astype('int16')
    m = F.merge(ev[['location', 'season', 'event_date', 'type']], on=['location', 'season'], how='inner')
    m['dist'] = (m.target_end_date - m.event_date).dt.days.abs() / 7
    m = m.sort_values(['model', 'reference_date', 'target_end_date', 'location', 'horizon', 'dist', 'type'], kind='stable')
    e = m.drop_duplicates(['model', 'reference_date', 'target_end_date', 'location', 'horizon'], keep='first').reset_index(drop=True)
    n_no_event_season = n_with_truth - len(e)
    del m, F
    lead = (e.event_date - e.reference_date).dt.days
    te = (e.target_end_date - e.event_date).dt.days
    re = (e.reference_date - e.event_date).dt.days
    phase = np.select([(e.dist <= 1) & (lead >= 7), e.dist >= 4], ['turn', 'stable'], default='shoulder')
    ph4 = np.select([phase == 'turn', (e.type == 'peak') & (te > 0) & (te <= 21) & (re >= -7), phase == 'stable'],
                    ['turn', 'post_peak', 'stable'], default='shoulder')
    ph4 = np.where((ph4 == 'turn') & (e.type == 'trough'), 'turn_trough', ph4)
    ph4 = np.where((ph4 == 'turn') & (e.type == 'peak'), 'turn_peak', ph4)
    e['phase'] = phase
    e['ph4'] = ph4
    e = e.rename(columns={'type': 'event_type'})
    print('labelled rows', len(e), f'{time.time() - t0:.0f}s', flush=True)

    Q = e[QC].to_numpy(float)
    y = e.y.to_numpy(float)
    e['med_log'] = np.log1p(Q[:, 11])
    e['r'] = np.log1p(y) - e['med_log']
    e['b56'] = np.clip(causal_b56(e), -1.5, 1.5)
    print('b56 done', f'{time.time() - t0:.0f}s', flush=True)

    keep = Q.max(axis=1) <= 1e6
    n_q_filter = int((~keep).sum())
    e = e[keep].reset_index(drop=True)
    Q = Q[keep]
    y = y[keep]

    ed = read_ed(hub)
    e = e.merge(growth_table(ed, lambda v: np.log(np.clip(v, 0, None) + 1e-3)).rename(columns={'g0': 'ged0', 'g1': 'ged1'}),
                on=['reference_date', 'location'], how='left')
    e = e.merge(growth_table(truth, np.log1p), on=['reference_date', 'location'], how='left')
    w0, c0 = wis_cov(Q, y)
    e['wis0'] = w0
    e['cov95_0'] = c0
    cols = (['model', 'reference_date', 'target_end_date', 'location', 'horizon', 'season', 'y',
             'event_date', 'event_type', 'dist', 'phase', 'ph4', 'med_log', 'r', 'b56', 'ged0', 'ged1',
             'g0', 'g1', 'wis0', 'cov95_0'] + QC)
    e = e[cols]
    e['horizon'] = e.horizon.astype('int8')
    e['dist'] = e.dist.astype('float32')
    for c in ('event_type', 'phase', 'ph4', 'model'):
        e[c] = e[c].astype('category')
    stats = {'rows_with_forecast': n_forecast_rows, 'rows_dropped_no_truth': n_no_truth,
             'rows_dropped_no_event_in_location_season': int(n_no_event_season),
             'rows_dropped_quantile_over_1e6': n_q_filter, 'rows_final': int(len(e)),
             'models': int(e.model.nunique()), 'n_events_all_locations': int(len(ev))}
    return e, stats


def main(hub, out_dir):
    t0 = time.time()
    out_dir = Path(out_dir)
    fpath = require_file(out_dir / 'forecasts_all.parquet', 'Run code/build_forecast_table.py first.')
    e, stats = label_and_score(pd.read_parquet(fpath), hub)
    e.to_parquet(out_dir / 'scoring_table.parquet', compression='zstd', index=False)
    main_panel = e[e.location != 'US']
    pm = main_panel.groupby('model', observed=True).agg(n_rows=('y', 'size'), all_wis=('wis0', 'mean'), all_cov95=('cov95_0', 'mean'))
    tp = main_panel[main_panel.ph4 == 'turn_peak'].groupby('model', observed=True).agg(
        n_turn_peak=('y', 'size'), turn_peak_wis=('wis0', 'mean'), turn_peak_cov95=('cov95_0', 'mean'))
    pm.join(tp).reset_index().to_csv(out_dir / 'scoring_per_model.csv', index=False)
    stats['seconds'] = round(time.time() - t0)
    pd.Series(stats).to_json(out_dir / 'scoring_table_build.json', indent=1)
    print(stats)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
