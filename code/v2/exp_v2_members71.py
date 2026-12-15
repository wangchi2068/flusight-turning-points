"""v2 Experiment 6: 71-model transfer evaluation (stratified by multi-season vs single-season).

Stratifies models cleanly:
- Multi-season (>=2 seasons): own-model LOSO seasonal residual allocation (no future-season self-leakage).
- Single-season (1 season): transfer of FluSight-ensemble LOSO seasonal table (cannot calibrate on own other seasons).
Also evaluates a pre-specified relative-width ceiling guard (W_log <= 3.5, reverting extreme wide-interval
forecasts to Q0) to cure exponential count-WIS blowup on degenerate wide-interval models.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY_MINI = Path(r'D:\codeg_work\论文相关\1215\output\flusight-review\work_new\mini')
STUDY_FULL = Path(r'C:\Users\wangchi2068\.gemini\antigravity\brain\540701f7-2de9-4c96-aa03-998e73e9bc64\scratch\study_full')

sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'v2'))

import revlib as r  # noqa: E402
import psra_core as pc  # noqa: E402


def main() -> None:
    if (STUDY_FULL / 'out' / 'scoring_table.parquet').exists():
        os.environ['FLUSIGHT_STUDY'] = str(STUDY_FULL)
    else:
        raise FileNotFoundError(f'Full multi-model scoring table not found at {STUDY_FULL / "out" / "scoring_table.parquet"}')

    t = r.load_scoring(models=None, seasons=(2023, 2024, 2025), us=False)
    t = r.prep_panel(t)
    t, _, _ = pc.add_calendar_and_residuals(t)

    # Identify eligible models: >= 200 peak-adjacent (turn_peak) subnational forecasts
    tp_counts = t[t['ph4'] == 'turn_peak'].groupby('model').size()
    elig_models = sorted(tp_counts[tp_counts >= 200].index.tolist())
    print(f'Eligible models (>=200 turn_peak rows): {len(elig_models)}')

    # Build FluSight-ensemble LOSO seasonal table (fallback / single-season transfer)
    em = t[t['model'] == 'FluSight-ensemble'].copy()
    tab_ens = pc.build_lambda_table(em, estimator='exact_wis', k=3, min_n=100, test_seasons=(2023, 2024, 2025))
    tab_ens_qr = pc.build_lambda_table(em, estimator='qratio', k=3, min_n=100, test_seasons=(2023, 2024, 2025))

    rows = []
    for mod in elig_models:
        sub = t[t['model'] == mod].copy().reset_index(drop=True)
        Q0 = sub[r.QC].to_numpy(float)
        y = sub['y'].to_numpy(float)
        s0 = r.score_rows(Q0, y)
        seasons_present = sorted(sub['season'].astype(int).unique().tolist())
        n_seasons = len(seasons_present)

        if n_seasons >= 2:
            # Multi-season: own-model LOSO exact_wis table (fallback to ensemble table only when bin < min_n)
            tab_mod = pc.build_lambda_table(sub, estimator='exact_wis', k=3, min_n=60, test_seasons=tuple(seasons_present))
            # Fill sparse bins (<60 rows) with ensemble LOSO table
            for key, val in tab_ens.items():
                sh_m = sub[(sub['season'] != key[0]) & (sub['horizon'] == key[1])]
                if len(sh_m) == 0 or pc.circular_week_mask(sh_m['week'].to_numpy(int), key[2], 3).sum() < 60:
                    tab_mod[key] = val
            stratum = 'multi_season_own_loso'
        else:
            tab_mod = tab_ens
            stratum = 'single_season_ensemble_prior'

        Q_raw, lam = pc.apply_psra(sub, Q0, tab_mod, lambda_down=0.7, w_max=None)
        Q_wguard, _ = pc.apply_psra(sub, Q0, tab_mod, lambda_down=0.7, w_max=3.5)

        sr = r.score_rows(Q_raw, y)
        sw = r.score_rows(Q_wguard, y)

        L0 = np.log1p(np.maximum(Q0, 0.0))
        W0 = L0[:, 21] - L0[:, 1]
        pre = (sub['ph4'] == 'turn_peak').to_numpy()

        d_log = float((sr['lwis'] - s0['lwis']).mean())
        d_cnt = float((sr['wis'] - s0['wis']).mean())
        d_log_wg = float((sw['lwis'] - s0['lwis']).mean())
        d_cnt_wg = float((sw['wis'] - s0['wis']).mean())

        rows.append({
            'model': mod,
            'stratum': stratum,
            'n_seasons': n_seasons,
            'n': int(len(sub)),
            'n_turn_peak': int(pre.sum()),
            'base_logwis': float(s0['lwis'].mean()),
            'base_cntwis': float(s0['wis'].mean()),
            'mean_w_log': float(W0.mean()),
            'pct_wide_gt35': float(100.0 * (W0 > 3.5).mean()),
            'd_log': d_log,
            'd_log_rel_pct': float(100.0 * d_log / s0['lwis'].mean()),
            'd_cnt': d_cnt,
            'd_cnt_rel_pct': float(100.0 * d_cnt / s0['wis'].mean()),
            'd_log_wguard': d_log_wg,
            'd_log_wguard_rel_pct': float(100.0 * d_log_wg / s0['lwis'].mean()),
            'd_cnt_wguard': d_cnt_wg,
            'd_cnt_wguard_rel_pct': float(100.0 * d_cnt_wg / s0['wis'].mean()),
            'cov_pre_orig': float(s0['cov'][pre].mean()),
            'cov_pre_psra': float(sr['cov'][pre].mean()),
        })

    df = pd.DataFrame(rows)
    outdir = ROOT / 'results' / 'v2'
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / 'members71_psra.csv', index=False)

    def _agg(sub_df: pd.DataFrame) -> dict:
        return {
            'n_models': int(len(sub_df)),
            'log_improved_n': int((sub_df['d_log'] < 0).sum()),
            'log_med_rel_pct': float(sub_df['d_log_rel_pct'].median()),
            'log_iqr_rel_pct': [float(sub_df['d_log_rel_pct'].quantile(0.25)), float(sub_df['d_log_rel_pct'].quantile(0.75))],
            'cnt_improved_n': int((sub_df['d_cnt'] < 0).sum()),
            'cnt_med_rel_pct': float(sub_df['d_cnt_rel_pct'].median()),
            'cnt_iqr_rel_pct': [float(sub_df['d_cnt_rel_pct'].quantile(0.25)), float(sub_df['d_cnt_rel_pct'].quantile(0.75))],
            'cnt_max_blowup': float(sub_df['d_cnt'].max()),
            'wguard_log_improved_n': int((sub_df['d_log_wguard'] < 0).sum()),
            'wguard_cnt_improved_n': int((sub_df['d_cnt_wguard'] < 0).sum()),
            'wguard_cnt_med_rel_pct': float(sub_df['d_cnt_wguard_rel_pct'].median()),
            'wguard_cnt_max_blowup': float(sub_df['d_cnt_wguard'].max()),
        }

    summary = {
        'all': _agg(df),
        'multi_season_own_loso': _agg(df[df['stratum'] == 'multi_season_own_loso']),
        'single_season_ensemble_prior': _agg(df[df['stratum'] == 'single_season_ensemble_prior']),
        'worst5_raw_cnt': df.sort_values('d_cnt', ascending=False).head(5)[['model', 'stratum', 'n', 'mean_w_log', 'd_cnt', 'd_cnt_wguard', 'd_log_rel_pct']].to_dict('records'),
    }
    (outdir / 'members71_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
