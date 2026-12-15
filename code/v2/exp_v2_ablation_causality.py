"""v2 Experiment 3: Bidirectional ablation, strict chronological causality, and hyperparameter sensitivity."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY_MINI = Path(r'D:\codeg_work\论文相关\1215\output\flusight-review\work_new\mini')
if 'FLUSIGHT_STUDY' not in os.environ and STUDY_MINI.exists():
    os.environ['FLUSIGHT_STUDY'] = str(STUDY_MINI)

sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'v2'))

import revlib as r  # noqa: E402
from revlib import Boot  # noqa: E402
import psra_core as pc  # noqa: E402


def main() -> None:
    e = r.ensemble_panel()
    e, Q0, y = pc.add_calendar_and_residuals(e)
    s0 = r.score_rows(Q0, y)
    boot = Boot(e, B=5000)

    tab_exact = pc.build_lambda_table(e, estimator='exact_wis', k=3, min_n=100, test_seasons=(2023, 2024, 2025))
    tab_qrat = pc.build_lambda_table(e, estimator='qratio', k=3, min_n=100, test_seasons=(2023, 2024, 2025))
    ed0 = e['ged0'].to_numpy(float)
    pre = (e['ph4'] == 'turn_peak').to_numpy()
    post = (e['ph4'] == 'post_peak').to_numpy()
    stab = (e['ph4'] == 'stable').to_numpy()

    def score_variant(name: str, Q: np.ndarray, mask: np.ndarray | None = None) -> dict:
        s = r.score_rows(Q, y)
        dl = s['lwis'] - s0['lwis']
        dc = s['wis'] - s0['wis']
        if mask is None:
            m = np.ones(len(e), dtype=bool)
        else:
            m = mask
        wl = boot.ratio('week', dl, mask=m)
        wc = boot.ratio('week', dc, mask=m)
        return {
            'variant': name,
            'n': int(m.sum()),
            'log_est': float(wl['est']),
            'log_lo': float(wl['lo']),
            'log_hi': float(wl['hi']),
            'cnt_est': float(wc['est']),
            'cnt_lo': float(wc['lo']),
            'cnt_hi': float(wc['hi']),
            'pre_log': float(dl[m & pre].mean()),
            'post_log': float(dl[m & post].mean()),
            'stab_log': float(dl[m & stab].mean()),
            'pre_cnt': float(dc[m & pre].mean()),
            'post_cnt': float(dc[m & post].mean()),
            'stab_cnt': float(dc[m & stab].mean()),
            'cov_pre': float(s['cov'][m & pre].mean()),
        }

    # 1. Bidirectional ablation (all components + constants)
    Q_full, _ = pc.apply_psra(e, Q0, tab_exact, lambda_down=0.7, use_ed_switch=True, use_floor=True)
    Q_qr, _ = pc.apply_psra(e, Q0, tab_qrat, lambda_down=0.7, use_ed_switch=True, use_floor=True)
    Q_seas_only, _ = pc.apply_psra(e, Q0, tab_exact, lambda_down=0.7, use_ed_switch=False, use_floor=True)
    Q_qrat_only, _ = pc.apply_psra(e, Q0, tab_qrat, lambda_down=0.7, use_ed_switch=False, use_floor=True)
    Q_nofloor, _ = pc.apply_psra(e, Q0, tab_exact, lambda_down=0.7, use_ed_switch=True, use_floor=False)

    Q_ed_30 = pc.apply_floor_log(Q0, np.where(np.isfinite(ed0) & (ed0 < 0), 0.7, 0.30))
    Q_ed_35 = pc.apply_floor_log(Q0, np.where(np.isfinite(ed0) & (ed0 < 0), 0.7, 0.35))
    Q_ed_50 = pc.apply_floor_log(Q0, np.where(np.isfinite(ed0) & (ed0 < 0), 0.7, 0.50))
    Q_const_40 = pc.apply_floor_log(Q0, np.full(len(e), 0.40))

    ablation = [
        score_variant('PSRA (exact WIS + ED switch)', Q_full),
        score_variant('PSRA-QR (quantile ratio + ED switch)', Q_qr),
        score_variant('Seasonal table only (exact WIS, no ED)', Q_seas_only),
        score_variant('Seasonal table only (q-ratio, no ED)', Q_qrat_only),
        score_variant('ED-sign only (0.35 up / 0.70 down)', Q_ed_35),
        score_variant('ED-sign only (0.30 up / 0.70 down)', Q_ed_30),
        score_variant('ED-sign only (0.50 up / 0.70 down)', Q_ed_50),
        score_variant('Constant lambda = 0.40 (no table, no ED)', Q_const_40),
        score_variant('PSRA without zero-floor reflection', Q_nofloor),
    ]

    # 2. Strict chronological causality (train strictly on seasons < ts)
    tab_chrono_exact = pc.build_lambda_table(e, estimator='exact_wis', k=3, min_n=100, test_seasons=(2024, 2025), chronological=True)
    tab_chrono_qrat = pc.build_lambda_table(e, estimator='qratio', k=3, min_n=100, test_seasons=(2024, 2025), chronological=True)
    Q_chr_exact, _ = pc.apply_psra(e, Q0, tab_chrono_exact, lambda_down=0.7)
    Q_chr_qrat, _ = pc.apply_psra(e, Q0, tab_chrono_qrat, lambda_down=0.7)

    chrono_rows = []
    for ss, train_desc in [(2024, '2023-24 only'), (2025, '2023-24 + 2024-25')]:
        sm = (e['season'] == ss).to_numpy()
        chrono_rows.append({'season': r.SEASON_LABEL[ss], 'eval_mode': f'Chronological ({train_desc})', **score_variant('PSRA-chron', Q_chr_exact, sm)})
        chrono_rows.append({'season': r.SEASON_LABEL[ss], 'eval_mode': f'Chronological ({train_desc})', **score_variant('PSRA-QR-chron', Q_chr_qrat, sm)})
        chrono_rows.append({'season': r.SEASON_LABEL[ss], 'eval_mode': 'LOSO (2 other seasons)', **score_variant('PSRA-LOSO', Q_full, sm)})
        chrono_rows.append({'season': r.SEASON_LABEL[ss], 'eval_mode': 'LOSO (2 other seasons)', **score_variant('PSRA-QR-LOSO', Q_qr, sm)})
    # Pooled 2024-26 chronological
    m2425 = (e['season'].isin([2024, 2025])).to_numpy()
    chrono_rows.append({'season': '2024-26 pooled', 'eval_mode': 'Chronological', **score_variant('PSRA-chron', Q_chr_exact, m2425)})
    chrono_rows.append({'season': '2024-26 pooled', 'eval_mode': 'LOSO', **score_variant('PSRA-LOSO', Q_full, m2425)})

    # 3. Hyperparameter sensitivity grid (circular distance)
    sens_rows = []
    for k in (2, 3, 4, 6):
        for mn in (50, 100, 200):
            tab_k = pc.build_lambda_table(e, estimator='exact_wis', k=k, min_n=mn, test_seasons=(2023, 2024, 2025))
            for ld in (0.60, 0.65, 0.70):
                Qk, _ = pc.apply_psra(e, Q0, tab_k, lambda_down=ld)
                sk = r.score_rows(Qk, y)
                dl = sk['lwis'] - s0['lwis']
                dc = sk['wis'] - s0['wis']
                sens_rows.append({
                    'k': k, 'n_min': mn, 'lambda_down': ld,
                    'pooled_log': float(dl.mean()),
                    'pooled_cnt': float(dc.mean()),
                    'pre_log': float(dl[pre].mean()),
                    'post_log': float(dl[post].mean()),
                    'stab_log': float(dl[stab].mean()),
                    's2023_log': float(dl[(e['season'] == 2023).to_numpy()].mean()),
                    's2024_log': float(dl[(e['season'] == 2024).to_numpy()].mean()),
                    's2025_log': float(dl[(e['season'] == 2025).to_numpy()].mean()),
                    's2023_cnt': float(dc[(e['season'] == 2023).to_numpy()].mean()),
                    's2024_cnt': float(dc[(e['season'] == 2024).to_numpy()].mean()),
                    's2025_cnt': float(dc[(e['season'] == 2025).to_numpy()].mean()),
                })

    outdir = ROOT / 'results' / 'v2'
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ablation).to_csv(outdir / 'ablation.csv', index=False)
    pd.DataFrame(chrono_rows).to_csv(outdir / 'chronological.csv', index=False)
    pd.DataFrame(sens_rows).to_csv(outdir / 'sensitivity.csv', index=False)
    (outdir / 'ablation_causality.json').write_text(
        json.dumps({'ablation': ablation, 'chronological': chrono_rows}, indent=2),
        encoding='utf-8',
    )

    print('\n=== BIDIRECTIONAL ABLATION ===')
    print(pd.DataFrame(ablation)[['variant', 'log_est', 'cnt_est', 'pre_log', 'post_log', 'stab_log']].to_string(index=False))
    print('\n=== STRICT CHRONOLOGICAL VS LOSO ===')
    print(pd.DataFrame(chrono_rows)[['season', 'eval_mode', 'variant', 'log_est', 'log_lo', 'log_hi', 'cnt_est', 'cnt_lo', 'cnt_hi']].to_string(index=False))
    df_s = pd.DataFrame(sens_rows)
    print(f'\n=== SENSITIVITY RANGE (36 configs) ===')
    print(f"log-WIS range: [{df_s.pooled_log.min():+.5f}, {df_s.pooled_log.max():+.5f}]")
    print(f"cnt-WIS range: [{df_s.pooled_cnt.min():+.3f}, {df_s.pooled_cnt.max():+.3f}]")


if __name__ == '__main__':
    main()
