"""Real-time vintage and reporting-delay sensitivity analysis.

1. Real-time vintages (2024-25 and 2025-26 seasons): at each forecast origin
   reference_date, computes the 56-day causal log-location shift b56 and the
   lag-1 growth signal g0 strictly from the historical truth snapshot committed
   on or before reference_date - 3 days (Wednesday submission deadline), then
   scores the resulting forecasts against final revised outcomes.
2. Additional 1-week reporting delay sensitivity across all three complete
   seasons (2023-26): restricts calibration residuals and growth signals to
   target_end_date <= reference_date - 14 days (lag-2).

Outputs: out/vintage_sensitivity.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from paths import P

REV = P('out/rev.pkl')
TRUTH = P('hub/target-data/target-hospital-admissions.csv')
OUT = P('out/vintage_sensitivity.json')
VINT_DIR = Path(os.environ.get(
    'FLUSIGHT_VINTAGES',
    str(Path(P('hub')).parent.parent / 'vintages')
))

LEV = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f"q{int(round(l * 1000)):03d}" for l in LEV]
I_MAP = {round(l, 4): i for i, l in enumerate(LEV)}


def score_metrics(Q, y):
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    mm = Q[:, 11]
    w = np.zeros(len(Q))
    pb = np.zeros(len(Q))
    pa = np.zeros(len(Q))
    K = 0
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1 - lo, 4)
        if hi not in I_MAP:
            continue
        l = Q[:, I_MAP[lo]]
        u = Q[:, I_MAP[hi]]
        a = 2 * lo
        w += (a / 2) * (u - l)
        pb += np.where(y < l, l - y, 0.0)
        pa += np.where(y > u, y - u, 0.0)
        K += 1
    wis = (0.5 * np.abs(y - mm) + w + pb + pa) / (K + 0.5)
    cov = ((Q[:, I_MAP[0.025]] <= y) & (y <= Q[:, I_MAP[0.975]])).astype(float)
    return wis, cov


def est_b_with_lag(e_all, truth_map_fn, max_lag_days=7, window=56, minn=6):
    """Estimate b56 and g0 for every row in e_all using truth_map_fn(ref_date)."""
    # e_all contains all ensemble rows (needed for past target_end_date residuals)
    e = e_all.copy()
    e['ref_dt'] = pd.to_datetime(e['reference_date'])
    e['tgt_dt'] = pd.to_datetime(e['target_end_date'])
    e['med_log'] = np.log1p(e['median'].to_numpy(float))

    ref_dates = sorted(e['ref_dt'].unique())
    b_map = {}
    g_map = {}
    for rd in ref_dates:
        tr = truth_map_fn(rd)
        if tr is None:
            continue
        # Cut truth at <= rd - max_lag_days
        cutoff = rd - pd.Timedelta(days=max_lag_days)
        tr_c = tr[tr['date'] <= cutoff].sort_values(['location', 'date'])
        t_dict = {(str(row.location), row.date): float(row.value) for row in tr_c.itertuples(index=False)}

        # Compute g0 from latest two available points <= cutoff per location
        for loc, g_loc in tr_c.groupby('location', sort=False):
            vals = g_loc['value'].to_numpy(float)
            if len(vals) >= 2 and np.isfinite(vals[-1]) and np.isfinite(vals[-2]):
                g_map[(str(loc), rd)] = float(np.log1p(vals[-1]) - np.log1p(vals[-2]))
            else:
                g_map[(str(loc), rd)] = np.nan

        # Past forecasts whose target_end_date is in [rd - window - (max_lag - 7), cutoff]
        # More cleanly: target_end_date in [rd - window, cutoff] (same 56d window truncated by lag)
        win_lo = rd - pd.Timedelta(days=window)
        hist = e[(e['tgt_dt'] >= win_lo) & (e['tgt_dt'] <= cutoff)]
        for loc, gh in hist.groupby('location', sort=False):
            ys = np.array([t_dict.get((str(loc), dt), np.nan) for dt in gh['tgt_dt']], float)
            rs = np.log1p(ys) - gh['med_log'].to_numpy(float)
            valid = np.isfinite(rs)
            if valid.sum() >= minn:
                b = float(np.clip(np.nanmedian(rs[valid]), -1.5, 1.5))
            else:
                b = 0.0
            b_map[(str(loc), rd)] = b

    b_arr = np.array([b_map.get((str(r.location), r.ref_dt), 0.0) for r in e.itertuples(index=False)], float)
    g_arr = np.array([g_map.get((str(r.location), r.ref_dt), np.nan) for r in e.itertuples(index=False)], float)
    return b_arr, g_arr


def main():
    d = pd.read_pickle(REV)
    e = d[(d.model == 'FluSight-ensemble') & (d.location != 'US') & (d.season < 2026)].copy()
    e = e.reset_index(drop=True)
    truth_final = pd.read_csv(TRUTH)
    truth_final['date'] = pd.to_datetime(truth_final['date'])
    truth_final['location'] = truth_final['location'].astype(str)
    truth_final = truth_final[['date', 'location', 'value']].dropna().drop_duplicates(['date', 'location'])

    Q0 = e[QC].to_numpy(float)
    Y = e['y'].to_numpy(float)
    w0, c0 = score_metrics(Q0, Y)

    R = {}

    # 1. Additional 1-week delay across all 3 seasons (2023-26)
    b_lag7, g_lag7 = est_b_with_lag(e, lambda rd: truth_final, max_lag_days=7)
    b_lag14, g_lag14 = est_b_with_lag(e, lambda rd: truth_final, max_lag_days=14)

    for tag, bb, gg in [('final_lag7', b_lag7, g_lag7), ('final_lag14', b_lag14, g_lag14)]:
        Q_sh = np.expm1(np.log1p(Q0) + bb[:, None])
        ws, cs = score_metrics(Q_sh, Y)
        u20 = np.where(np.isfinite(gg), gg > 0.20, False)
        gw20 = np.where(u20, ws, w0)
        res = {
            'n': int(len(e)),
            'orig_all_wis': float(w0.mean()),
            'logshift_all_wis': float(ws.mean()),
            'gate_0.20_wis': float(gw20.mean()),
            'gate_0.20_delta': float((gw20 - w0).mean()),
            'gate_0.20_trigger': float(u20.mean()),
        }
        for ph in ['turn_peak', 'post_peak', 'stable']:
            m = (e.ph4 == ph).to_numpy()
            res[ph] = {
                'n': int(m.sum()),
                'orig_cov': float(c0[m].mean()),
                'orig_wis': float(w0[m].mean()),
                'shift_cov': float(cs[m].mean()),
                'shift_wis': float(ws[m].mean()),
                'gate_0.20_wis': float(gw20[m].mean()),
            }
        R[tag] = res

    # 2. Real-time vintage comparison on 2024-25 & 2025-26 seasons (where snapshots exist)
    manifest_path = VINT_DIR / 'manifest.json'
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding='utf-8'))
        snap_cache = {}
        for rd_str, sha in man.items():
            if sha not in snap_cache:
                df_v = pd.read_csv(VINT_DIR / f'{sha}.csv')
                df_v['date'] = pd.to_datetime(df_v['date'])
                df_v['location'] = df_v['location'].astype(str)
                df_v['value'] = pd.to_numeric(df_v['value'], errors='coerce')
                snap_cache[sha] = df_v[['date', 'location', 'value']].dropna().drop_duplicates(['date', 'location'])

        def rt_truth(rd):
            sha = man.get(rd.strftime('%Y-%m-%d'))
            return snap_cache.get(sha) if sha else None

        b_rt, g_rt = est_b_with_lag(e, rt_truth, max_lag_days=7)
        m2425 = (e['season'].isin([2024, 2025])).to_numpy()

        v_res = {}
        for tag, bb, gg in [('final_2426', b_lag7, g_lag7), ('vintage_2426', b_rt, g_rt)]:
            Q_sh = np.expm1(np.log1p(Q0) + bb[:, None])
            ws, cs = score_metrics(Q_sh, Y)
            u20 = np.where(np.isfinite(gg), gg > 0.20, False)
            gw20 = np.where(u20, ws, w0)
            sub = {
                'n_all': int(m2425.sum()),
                'orig_all_wis': float(w0[m2425].mean()),
                'logshift_all_wis': float(ws[m2425].mean()),
                'gate_0.20_wis': float(gw20[m2425].mean()),
                'gate_0.20_delta': float((gw20[m2425] - w0[m2425]).mean()),
                'gate_0.20_trigger': float(u20[m2425].mean()),
            }
            for ph in ['turn_peak', 'post_peak', 'stable']:
                m = m2425 & (e.ph4 == ph).to_numpy()
                sub[ph] = {
                    'n': int(m.sum()),
                    'orig_cov': float(c0[m].mean()),
                    'orig_wis': float(w0[m].mean()),
                    'shift_cov': float(cs[m].mean()),
                    'shift_wis': float(ws[m].mean()),
                }
            for s in [2024, 2025]:
                ms = (e.season == s).to_numpy()
                sub[f'season_{s}'] = {
                    'n': int(ms.sum()),
                    'orig_wis': float(w0[ms].mean()),
                    'gate_0.20_wis': float(gw20[ms].mean()),
                    'gate_0.20_delta': float((gw20[ms] - w0[ms]).mean()),
                    'gate_0.20_trigger': float(u20[ms].mean()),
                }
            v_res[tag] = sub
        R['realtime_vintages_2426'] = v_res
        R['vintage_snapshots_used'] = len(snap_cache)
    else:
        print(f'WARNING: manifest missing at {manifest_path}; skipping real-time vintage sensitivity.')

    json.dump(R, open(OUT, 'w'), indent=1)
    print('saved', OUT)
    print('lag7 vs lag14 turn_peak shift:',
          round(R['final_lag7']['turn_peak']['shift_cov'], 3), round(R['final_lag7']['turn_peak']['shift_wis'], 1),
          'vs', round(R['final_lag14']['turn_peak']['shift_cov'], 3), round(R['final_lag14']['turn_peak']['shift_wis'], 1))
    if 'realtime_vintages_2426' in R:
        rv = R['realtime_vintages_2426']
        print('24-26 final vs vintage turn_peak:',
              round(rv['final_2426']['turn_peak']['shift_cov'], 3), round(rv['final_2426']['turn_peak']['shift_wis'], 1),
              'vs', round(rv['vintage_2426']['turn_peak']['shift_cov'], 3), round(rv['vintage_2426']['turn_peak']['shift_wis'], 1))
        print('24-26 gate delta final vs vintage:',
              round(rv['final_2426']['gate_0.20_delta'], 2), 'vs', round(rv['vintage_2426']['gate_0.20_delta'], 2))


if __name__ == '__main__':
    main()
