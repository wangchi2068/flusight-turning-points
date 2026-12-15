"""v2 Experiments 4 & 5: 2026-27 9-week check with shift guards, 14-day ED lag, and real-time vintages."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY_MINI = Path(r'D:\codeg_work\论文相关\1215\output\flusight-review\work_new\mini')
SCRATCH = Path(r'C:\Users\wangchi2068\.gemini\antigravity\brain\540701f7-2de9-4c96-aa03-998e73e9bc64\scratch')
if 'FLUSIGHT_STUDY' not in os.environ and STUDY_MINI.exists():
    os.environ['FLUSIGHT_STUDY'] = str(STUDY_MINI)

sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'v2'))

import revlib as r  # noqa: E402
from revlib import Boot  # noqa: E402
import psra_core as pc  # noqa: E402


def _boot_summary(boot: Boot, s0: dict, Q0: np.ndarray, Q: np.ndarray, label: str, extra: dict | None = None) -> dict:
    s = r.score_rows(Q, s0['y'])
    dl = s['lwis'] - s0['lwis']
    dc = s['wis'] - s0['wis']
    wl = boot.ratio('week', dl)
    wc = boot.ratio('week', dc)
    changed = float((np.abs(Q - Q0).max(1) > 1e-12).mean())
    out = {
        'label': label,
        'n': int(len(Q)),
        'applied_pct': float(100.0 * changed),
        'log_est': float(wl['est']),
        'log_lo': float(wl['lo']),
        'log_hi': float(wl['hi']),
        'cnt_est': float(wc['est']),
        'cnt_lo': float(wc['lo']),
        'cnt_hi': float(wc['hi']),
        'cov_orig': float(s0['cov'].mean()),
        'cov_new': float(s['cov'].mean()),
    }
    if extra:
        out.update(extra)
    return out


def build_2026_panel(hosp: pd.DataFrame) -> pd.DataFrame:
    """Build full 9-week 2026-27 subnational scored panel (n=1,560) directly from forecasts_all.parquet."""
    fa = pd.read_parquet(STUDY_MINI / 'out' / 'forecasts_all.parquet')
    fa['reference_date'] = pd.to_datetime(fa['reference_date'])
    fa['target_end_date'] = pd.to_datetime(fa['target_end_date'])
    fa26 = fa[(fa['model'] == 'FluSight-ensemble') & (fa['reference_date'] >= '2026-08-01') & (fa['location'] != 'US')].copy()
    fa26['location'] = fa26['location'].astype(str).str.zfill(2)
    h_sub = hosp[hosp['location'] != 'US'].rename(columns={'date': 'target_end_date', 'value': 'y'})[['location', 'target_end_date', 'y']]
    fa26 = fa26.merge(h_sub, on=['location', 'target_end_date'], how='inner')
    fa26 = fa26[fa26['y'].notna()].copy()

    # Exact revlib lagged ED growth (eps = 0.001 matching table scoring)
    ed_g = r.ed_growth(0.001)
    fa26 = fa26.merge(ed_g, on=['reference_date', 'location'], how='left')
    # Also attach b56 from trailing 56-day observed hospital residuals for v1 rule comparison
    fa26['ref_key'] = fa26['reference_date'].dt.strftime('%Y-%m-%d')
    fa26['season'] = 2026
    fa26 = pc.attach_lagged_us_hosp(fa26, hosp)
    fa26, _, _ = pc.add_calendar_and_residuals(fa26)
    fa26 = fa26.sort_values(['model', 'location', 'reference_date', 'horizon']).reset_index(drop=True)
    return fa26


def attach_b56_2026(fa26: pd.DataFrame, hosp: pd.DataFrame) -> pd.DataFrame:
    """Compute causal 56-day trailing hospital residual median b56 and g0/g1 for 2026-27 (for v1 rule comparator)."""
    h_map = hosp.set_index(['location', 'date'])['value'].to_dict()
    h_s = hosp.copy().sort_values(['location', 'date'])
    h_s['l'] = np.log1p(np.clip(h_s['value'], 0, None))
    h_s['gr'] = h_s.groupby('location')['l'].diff()
    h_s['g0'] = h_s.groupby('location')['gr'].shift(1)
    h_s['g1'] = h_s.groupby('location')['gr'].shift(2)
    g_df = h_s[['date', 'location', 'g0', 'g1']].rename(columns={'date': 'reference_date'})
    out = fa26.merge(g_df, on=['reference_date', 'location'], how='left')

    # Trailing 56-day median residual per (reference_date, location)
    b56_map = {}
    for rd in sorted(out['reference_date'].unique()):
        lag = (rd - out['target_end_date']).dt.days
        hist = out[lag.between(7, 56)]
        for loc, g in hist.groupby('location'):
            if len(g) >= 6:
                res = np.log1p(g['y'].to_numpy(float)) - np.log1p(g['q500'].to_numpy(float))
                b56_map[(rd, loc)] = float(np.clip(np.median(res), -1.5, 1.5))
    out['b56'] = [b56_map.get((rd, loc), 0.0) for rd, loc in zip(out['reference_date'], out['location'])]
    return out


def compute_rt_ed_growth(panel: pd.DataFrame, ed_dir: Path, eps: float = 0.001) -> pd.Series:
    """Compute exact real-time lagged ED growth ged0_rt from scratch/vintages_ed snapshots."""
    manifest = json.loads((ed_dir / 'manifest.json').read_text(encoding='utf-8'))
    ed_cache: dict[str, pd.Series] = {}
    for ref_key, sha in manifest.items():
        p_csv = ed_dir / f'{sha}.csv'
        if p_csv.exists():
            df = pd.read_csv(p_csv, parse_dates=['date'], dtype={'location': str})
            df['location'] = df['location'].str.zfill(2)
            s = df.set_index(['location', 'date'])['value'].dropna().astype(float)
            ed_cache[ref_key] = s

    ged0_rt = pd.Series(np.nan, index=panel.index, dtype=float)
    for key, idx in panel.groupby('ref_key').groups.items():
        if key not in ed_cache:
            continue
        ed_s = ed_cache[key]
        rd = pd.Timestamp(key)
        locs = panel.loc[idx, 'location'].to_numpy()
        d7 = rd - pd.Timedelta(days=7)
        d14 = rd - pd.Timedelta(days=14)
        v7 = ed_s.reindex(pd.MultiIndex.from_arrays([locs, [d7] * len(locs)])).to_numpy(float)
        v14 = ed_s.reindex(pd.MultiIndex.from_arrays([locs, [d14] * len(locs)])).to_numpy(float)
        ged0_rt.loc[idx] = np.log(np.clip(v7, 0.0, None) + eps) - np.log(np.clip(v14, 0.0, None) + eps)
    return ged0_rt


def main() -> None:
    em = r.ensemble_panel()
    hosp = r.hosp_series()
    em = pc.attach_lagged_us_hosp(em, hosp)
    em, Qm, ym = pc.add_calendar_and_residuals(em)
    s0_m = r.score_rows(Qm, ym)
    s0_m['y'] = ym
    boot_m = Boot(em, B=5000)

    tab_exact = pc.build_lambda_table(em, estimator='exact_wis', k=3, min_n=100, test_seasons=(2023, 2024, 2025, 2026))
    tab_qrat = pc.build_lambda_table(em, estimator='qratio', k=3, min_n=100, test_seasons=(2023, 2024, 2025, 2026))

    # ---- A. 2026-27 full 9-week panel (n=1,560) & shift guards on BOTH 2023-26 and 2026-27
    fa26 = attach_b56_2026(build_2026_panel(hosp), hosp)
    Q26 = fa26[r.QC].to_numpy(float)
    y26 = fa26['y'].to_numpy(float)
    s0_26 = r.score_rows(Q26, y26)
    s0_26['y'] = y26
    boot_26 = Boot(fa26, B=5000)

    # Lagged weekly US hospital admissions available at origin across the 9 ref weeks vs 2023-25 same weeks
    us_26_med = float(fa26[['reference_date', 'us_hosp_lag1']].drop_duplicates()['us_hosp_lag1'].median())
    em_oct_dec = em[em['week'].isin(fa26['week'].unique())]
    us_past_med = float(em_oct_dec[['reference_date', 'us_hosp_lag1']].drop_duplicates()['us_hosp_lag1'].median())

    Q26_psra, _ = pc.apply_psra(fa26, Q26, tab_exact, lambda_down=0.7)
    Q26_qr, _ = pc.apply_psra(fa26, Q26, tab_qrat, lambda_down=0.7)
    Q26_v1, _ = r.apply_spec(fa26, Q26, gate_kind='ed_accel', ramp='lin2t1', bpos=True)
    ed26 = fa26['ged0'].to_numpy(float)
    Q26_edsign = pc.apply_floor_log(Q26, np.where(np.isfinite(ed26) & (ed26 < 0), 0.7, 0.35))

    # Rumack Seasonal PIT on 2026-27 calibrated from all 2023-26 ensemble forecasts
    pit_cal = pc.compute_pit(Qm, ym)
    Q26_rum = Q26.copy()
    for h in (0, 1, 2, 3):
        mh = (em['horizon'] == h).to_numpy()
        sw = em.loc[mh, 'week'].to_numpy(int)
        pt = pit_cal[mh]
        for w in fa26.loc[fa26['horizon'] == h, 'week'].unique():
            tr = pt[pc.circular_week_mask(sw, int(w), 3)]
            idx = fa26.index[(fa26['horizon'] == h) & (fa26['week'] == w)].to_numpy()
            if len(tr) >= 100:
                Q26_rum[idx] = pc._apply_pit(Q26[idx], tr)

    # Shift guards on both 2023-26 (em) and 2026-27 (fa26)
    Qm_psra, _ = pc.apply_psra(em, Qm, tab_exact, lambda_down=0.7)
    rev_m_lvl = pc.level_shift_guard(em, em, mult=1.5, k=3)
    rev_26_lvl = pc.level_shift_guard(fa26, em, mult=1.5, k=3)
    rev_m_cov = pc.recent_cov_guard(em, Qm, ym, thresh=0.97, lookback_days=28, min_n=100)
    rev_26_cov = pc.recent_cov_guard(fa26, Q26, y26, thresh=0.97, lookback_days=28, min_n=100)

    Qm_lvl = np.where(rev_m_lvl[:, None], Qm, Qm_psra)
    Q26_lvl = np.where(rev_26_lvl[:, None], Q26, Q26_psra)
    Qm_cov = np.where(rev_m_cov[:, None], Qm, Qm_psra)
    Q26_cov = np.where(rev_26_cov[:, None], Q26, Q26_psra)

    results_2026 = [
        _boot_summary(boot_26, s0_26, Q26, Q26_psra, 'PSRA (raw, 2026-27)'),
        _boot_summary(boot_26, s0_26, Q26, Q26_qr, 'PSRA-QR (raw, 2026-27)'),
        _boot_summary(boot_26, s0_26, Q26, Q26_lvl, 'PSRA + intensity guard (>1.5x cal-max)', {'reverted_pct': float(100.0 * rev_26_lvl.mean())}),
        _boot_summary(boot_26, s0_26, Q26, Q26_cov, 'PSRA + coverage guard (recent >=0.97)', {'reverted_pct': float(100.0 * rev_26_cov.mean())}),
        _boot_summary(boot_26, s0_26, Q26, Q26_edsign, 'ED-sign only (0.35/0.70, 2026-27)'),
        _boot_summary(boot_26, s0_26, Q26, Q26_v1, 'v1 ED-accel rule (2026-27)'),
        _boot_summary(boot_26, s0_26, Q26, Q26_rum, 'Rumack seasonal PIT (2026-27)'),
    ]
    guards_2326 = [
        _boot_summary(boot_m, s0_m, Qm, Qm_psra, 'PSRA (raw, 2023-26)'),
        _boot_summary(boot_m, s0_m, Qm, Qm_lvl, 'PSRA + intensity guard (2023-26)', {'reverted_pct': float(100.0 * rev_m_lvl.mean())}),
        _boot_summary(boot_m, s0_m, Qm, Qm_cov, 'PSRA + coverage guard (2023-26)', {'reverted_pct': float(100.0 * rev_m_cov.mean())}),
    ]

    # ---- B. 14-day ED lag check (ged1) on 2023-26
    Qm_lag14, _ = pc.apply_psra(em, Qm, tab_exact, lambda_down=0.7, ed_col='ged1')
    Qm_qr_lag14, _ = pc.apply_psra(em, Qm, tab_qrat, lambda_down=0.7, ed_col='ged1')

    # ---- C. Real-time rebuilt ED vintages on 2025-26 (28 snapshots in scratch/vintages_ed)
    ed_rt = compute_rt_ed_growth(em, SCRATCH / 'vintages_ed', eps=0.001)
    em['ged0_rt'] = ed_rt
    m25 = (em['season'] == 2025).to_numpy()
    m_rt = m25 & np.isfinite(ed_rt.to_numpy(float))

    # Score PSRA on 2025-26: final ED vs real-time ED (matching v1 exp9_week exact 28-week scope n=5,824)
    Qm_25_rt, _ = pc.apply_psra(em, Qm, tab_exact, lambda_down=0.7, ed_col='ged0_rt')
    Qm_qr_25_rt, _ = pc.apply_psra(em, Qm, tab_qrat, lambda_down=0.7, ed_col='ged0_rt')

    def _masked(label: str, Q: np.ndarray, mask: np.ndarray) -> dict:
        s = r.score_rows(Q, ym)
        dl = s['lwis'] - s0_m['lwis']
        dc = s['wis'] - s0_m['wis']
        wl = boot_m.ratio('week', dl, mask=mask)
        wc = boot_m.ratio('week', dc, mask=mask)
        return {
            'label': label,
            'n': int(mask.sum()),
            'weeks': int(em.loc[mask, 'ref_key'].nunique()),
            'log_est': float(wl['est']),
            'log_lo': float(wl['lo']),
            'log_hi': float(wl['hi']),
            'cnt_est': float(wc['est']),
            'cnt_lo': float(wc['lo']),
            'cnt_hi': float(wc['hi']),
        }

    # Switch agreement rate between final ged0 and real-time ged0_rt on matched 2025-26 rows
    neg_fin = np.isfinite(em.loc[m_rt, 'ged0'].to_numpy(float)) & (em.loc[m_rt, 'ged0'].to_numpy(float) < 0)
    neg_rt = em.loc[m_rt, 'ged0_rt'].to_numpy(float) < 0
    ed_switch_agree = float(100.0 * (neg_fin == neg_rt).mean())

    lag_and_rt = [
        _masked('PSRA (2023-26, 7-day ED lag)', Qm_psra, np.ones(len(em), dtype=bool)),
        _masked('PSRA (2023-26, 14-day ED lag)', Qm_lag14, np.ones(len(em), dtype=bool)),
        _masked('PSRA-QR (2023-26, 14-day ED lag)', Qm_qr_lag14, np.ones(len(em), dtype=bool)),
        _masked('PSRA (2025-26, revised final ED)', Qm_psra, m25),
        _masked('PSRA (2025-26, real-time ED vintages)', Qm_25_rt, m25),
        _masked('PSRA-QR (2025-26, real-time ED vintages)', Qm_qr_25_rt, m25),
    ]

    # Note: Verify PSRA independence from real-time hospital reporting revisions
    # In 2024-26, hospital revisions only affect b56 (v1), NOT PSRA (which uses other seasons + ED sign).
    payload = {
        'panel_2026': {
            'n': int(len(fa26)),
            'weeks': int(fa26['ref_key'].nunique()),
            'orig_cov': float(s0_26['cov'].mean()),
            'orig_logwis': float(s0_26['lwis'].mean()),
            'orig_cntwis': float(s0_26['wis'].mean()),
            'us_hosp_med_2026_oct_dec': us_26_med,
            'us_hosp_med_2023_25_oct_dec': us_past_med,
        },
        'results_2026': results_2026,
        'guards_2023_26': guards_2326,
        'lag_and_realtime': lag_and_rt,
        'realtime_ed_matched_rows_2025': int(m_rt.sum()),
        'realtime_ed_switch_agreement_pct': ed_switch_agree,
    }

    outdir = ROOT / 'results' / 'v2'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'later_2026_and_realtime.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')

    print('\n=== 2026-27 FULL 9 WEEKS (n=1,560) & SHIFT GUARDS ===')
    print(pd.DataFrame(results_2026)[['label', 'n', 'log_est', 'log_lo', 'log_hi', 'cnt_est', 'cnt_lo', 'cnt_hi', 'cov_new']].to_string(index=False))
    print('\n=== SHIFT GUARDS ON 2023-26 ===')
    print(pd.DataFrame(guards_2326)[['label', 'log_est', 'log_lo', 'log_hi', 'cnt_est', 'cnt_lo', 'cnt_hi']].to_string(index=False))
    print(f'\n=== 14-DAY LAG & REAL-TIME ED VINTAGES (ED switch agreement = {ed_switch_agree:.2f}% on {m_rt.sum()} matched rows) ===')
    print(pd.DataFrame(lag_and_rt)[['label', 'n', 'log_est', 'log_lo', 'log_hi', 'cnt_est', 'cnt_lo', 'cnt_hi']].to_string(index=False))


if __name__ == '__main__':
    main()
