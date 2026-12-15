"""Generate authoritative `manuscript/v2/numbers.json` and 5 LaTeX tables from `results/v2/`."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))

import tablelib as tl  # noqa: E402
from tablelib import Panel, RULE, Table  # noqa: E402


RES = ROOT / 'results' / 'v2'
MAN = ROOT / 'manuscript' / 'v2'
TEX_DIR = MAN / 'tables'
HTML_DIR = MAN / 'tables_html'

_MATH_SUB = {
    '\u2212': '$-$',
    '\u00b1': r'$\pm$',
    '\u2265': r'$\ge$',
    '\u2264': r'$\le$',
    '\u0394': r'$\Delta$',
    '\u03bb': r'$\lambda$',
    '\u00d7': r'$\times$',
    '\u2002': r'\quad ',
}


def _f(v: float, dec: int = 3, signed: bool = False) -> str:
    if not np.isfinite(v):
        return '—'
    s = f'{abs(v):,.{dec}f}'
    if v < 0 and round(v, dec) != 0:
        return f'\u2212{s}'
    if signed and round(v, dec) != 0:
        return f'+{s}'
    if signed:
        return f'0.{"0" * dec}' if dec > 0 else '0'
    return s


def _ci_str(est: float, lo: float, hi: float, dec: int = 3) -> str:
    return f'{_f(est, dec, signed=True)} [{_f(lo, dec, signed=True)}, {_f(hi, dec, signed=True)}]'


def _tex_ci(est: float, lo: float, hi: float, dec: int = 3, signed_pos: bool = True) -> str:
    def fmt(x: float) -> str:
        s = f'{abs(x):,.{dec}f}'
        if x < 0 and round(x, dec) != 0:
            return f'$-${s}'
        if signed_pos and round(x, dec) != 0:
            return f'+{s}'
        return s
    return f'[{fmt(lo)}, {fmt(hi)}]'


def _finalize_tex_math(tex_dir: Path, uniform_width_files: set[str] | None = None) -> None:
    mpath = tex_dir / 'manifest.json'
    manifest = json.loads(mpath.read_text(encoding='utf-8'))
    uniform_width_files = uniform_width_files or set()
    for entry in manifest['tables']:
        p = tex_dir / entry['path']
        txt = p.read_text(encoding='utf-8')
        for u_ch, tex_rep in _MATH_SUB.items():
            txt = txt.replace(u_ch, tex_rep)
        # Format mathematical variables/operators cleanly in headers/notes/labels
        txt = re.sub(r'\bb56\+ED\b', r'$b_{56}+$ED', txt)
        txt = re.sub(r'\bw\$\\pm\$3\b', r'$w\\pm 3$', txt)
        txt = re.sub(r'\bd = ', r'$d=$ ', txt)
        txt = txt.replace(r'\emph{n}', '$n$')
        txt = txt.replace(' n = ', ' $n=$ ')
        txt = txt.replace('(n = ', '($n=$ ')
        txt = txt.replace(' n ', ' $n$ ')
        txt = txt.replace('(< test season)', '($<$ test season)')
        # Unify multi-panel table widths cleanly to \linewidth (prevents Overfull on wide panels)
        if p.name in uniform_width_files:
            txt = txt.replace(r'\adjustbox{max width=\linewidth}{%', r'\adjustbox{width=\linewidth}{%')
        b = txt.encode('utf-8')
        p.write_bytes(b)
        entry['sha256'] = hashlib.sha256(b).hexdigest()
    mpath.write_text(json.dumps(manifest, indent=1), encoding='utf-8')


def main() -> None:
    main_res = json.loads((RES / 'main_results.json').read_text(encoding='utf-8'))
    ab_res = json.loads((RES / 'ablation_causality.json').read_text(encoding='utf-8'))
    later_res = json.loads((RES / 'later_2026_and_realtime.json').read_text(encoding='utf-8'))

    df_base = pd.read_csv(RES / 'baselines_table.csv')
    df_phase = pd.read_csv(RES / 'phase_decomp.csv')
    df_season = pd.read_csv(RES / 'per_season.csv')
    df_ab = pd.read_csv(RES / 'ablation.csv')
    df_chron = pd.read_csv(RES / 'chronological.csv')
    df_sens = pd.read_csv(RES / 'sensitivity.csv')

    diag = main_res['diagnostic']
    psra = main_res['psra']
    pqr = main_res['psra_qr']
    v1 = main_res['v1']

    def b_row(arm_name: str) -> pd.Series:
        return df_base[df_base['arm'] == arm_name].iloc[0]

    p26 = later_res['panel_2026']
    r26 = {x['label']: x for x in later_res['results_2026']}
    g23 = {x['label']: x for x in later_res['guards_2023_26']}
    lrt = {x['label']: x for x in later_res['lag_and_realtime']}
    ab_map = {x['variant']: x for x in ab_res['ablation']}

    rum_seas = b_row('Rumack seasonal PIT (w+/-3)')
    ols_up = b_row('OLS b56+ED (upper)')
    qr_ed = b_row('QR b56+ED')
    aci_sym = b_row('ACI symmetric (pooled, nested)')
    aci_asym = b_row('ACI asymmetric (pooled, nested)')
    roll_pit = b_row('Rolling PIT (28d)')
    cqr = b_row('Separate-tail CQR (28d)')
    pid = b_row('PID scorecaster')

    chron_pool = df_chron[(df_chron['season'] == '2024-26 pooled') & (df_chron['eval_mode'] == 'Chronological')].iloc[0]
    loso_pool = df_chron[(df_chron['season'] == '2024-26 pooled') & (df_chron['eval_mode'] == 'LOSO')].iloc[0]

    # Exact retention fractions (all > 92%)
    lvl_log_ret = 100.0 * g23['PSRA + intensity guard (2023-26)']['log_est'] / psra['log_est']
    lvl_cnt_ret = 100.0 * g23['PSRA + intensity guard (2023-26)']['cnt_est'] / psra['cnt_est']
    cov_log_ret = 100.0 * g23['PSRA + coverage guard (2023-26)']['log_est'] / psra['log_est']
    cov_cnt_ret = 100.0 * g23['PSRA + coverage guard (2023-26)']['cnt_est'] / psra['cnt_est']

    # Only include keys actively rendered into sections/*.tex (100% key utilization)
    numbers = {
        'N_TOTAL': f"{diag['n_total']:,}",
        'BASE_LOGWIS': f"{diag['base_logwis']:.3f}",
        'BASE_CNTWIS': f"{diag['base_cntwis']:.2f}",
        'BASE_COV_ALL': f"{diag['base_cov_all']:.3f}",
        'PRE_N': f"{diag['pre']['n']:,}",
        'PRE_COV': f"{diag['pre']['cov']:.3f}",
        'PRE_ABOVE': f"{diag['pre']['above']:,}",
        'PRE_BELOW': f"{diag['pre']['below']:,}",
        'PRE_DM1_N': f"{diag['pre_d_m1']['n']:,}",
        'PRE_DM1_COV': f"{diag['pre_d_m1']['cov']:.3f}",
        'PRE_D0_COV': f"{diag['pre_d_0']['cov']:.3f}",
        'PRE_DP1_COV': f"{diag['pre_d_p1']['cov']:.3f}",
        'POST_N': f"{diag['post']['n']:,}",
        'POST_COV': f"{diag['post']['cov']:.3f}",
        'POST_ABOVE': f"{diag['post']['above']:,}",
        'POST_BELOW': f"{diag['post']['below']:,}",
        'ED_HI_COV': f"{diag['ed_gt_015']['cov']:.3f}",
        'ED_HI_CI': _tex_ci(0.0, diag['ed_gt_015']['cov_lo'], diag['ed_gt_015']['cov_hi'], 3, signed_pos=False),
        'ED_MID_COV': f"{diag['ed_near_0']['cov']:.3f}",
        'ED_MID_CI': _tex_ci(0.0, diag['ed_near_0']['cov_lo'], diag['ed_near_0']['cov_hi'], 3, signed_pos=False),

        'PSRA_LOG': f"{psra['log_est']:.4f}".replace('-', r'$-$'),
        'PSRA_LOG_REL': f"{abs(psra['log_rel_pct']):.1f}",
        'PSRA_LOG_CI': _tex_ci(psra['log_est'], psra['log_lo'], psra['log_hi'], 4),
        'PSRA_LOG_MBB4': _tex_ci(psra['log_est'], psra['log_mbb4_lo'], psra['log_mbb4_hi'], 4),
        'PSRA_LOG_MBB8': _tex_ci(psra['log_est'], psra['log_mbb8_lo'], psra['log_mbb8_hi'], 4),
        'PSRA_CNT': f"{psra['cnt_est']:.2f}".replace('-', r'$-$'),
        'PSRA_CNT_REL': f"{abs(psra['cnt_rel_pct']):.1f}",
        'PSRA_CNT_CI': _tex_ci(psra['cnt_est'], psra['cnt_lo'], psra['cnt_hi'], 2),
        'PSRA_CNT_MBB4': _tex_ci(psra['cnt_est'], psra['cnt_mbb4_lo'], psra['cnt_mbb4_hi'], 2),
        'PSRA_CNT_MBB8': _tex_ci(psra['cnt_est'], psra['cnt_mbb8_lo'], psra['cnt_mbb8_hi'], 2),
        'PSRA_PRE_LOG': f"{psra['pre_log']:.3f}".replace('-', r'$-$'),
        'PSRA_PRE_CNT': f"{psra['pre_cnt']:.1f}".replace('-', r'$-$'),
        'PSRA_POST_LOG': f"+{psra['post_log']:.3f}",
        'PSRA_COV_PRE': f"{psra['cov_pre']:.3f}",
        'PSRA_COV_ALL': f"{psra['cov_all']:.3f}",
        'PSRA_TOP5_LOG': f"{100 * psra['top5_log_share']:.1f}",
        'PSRA_TOP5_CNT': f"{100 * psra['top5_cnt_share']:.1f}",
        'PSRA_CNT_W_ORIG': f"{psra['cnt_width_pre_orig']:.1f}",
        'PSRA_CNT_W_NEW': f"{psra['cnt_width_pre_new']:.1f}",
        'PSRA_CNT_W_PCT': f"+{psra['cnt_width_pre_pct']:.1f}",

        'PSRA_S23_LOG': f"{psra['s2023_log']:.4f}".replace('-', r'$-$'),
        'PSRA_S24_LOG': f"{psra['s2024_log']:.4f}".replace('-', r'$-$'),
        'PSRA_S25_LOG': f"{psra['s2025_log']:.4f}".replace('-', r'$-$'),
        'PSRA_S23_CNT': f"{psra['s2023_cnt']:.2f}".replace('-', r'$-$'),
        'PSRA_S24_CNT': f"{psra['s2024_cnt']:.2f}".replace('-', r'$-$'),
        'PSRA_S25_CNT': f"{psra['s2025_cnt']:.2f}".replace('-', r'$-$'),

        'PQR_LOG': f"{pqr['log_est']:.4f}".replace('-', r'$-$'),
        'PQR_LOG_CI': _tex_ci(pqr['log_est'], pqr['log_lo'], pqr['log_hi'], 4),
        'PQR_CNT': f"{pqr['cnt_est']:.2f}".replace('-', r'$-$'),
        'PQR_CNT_CI': _tex_ci(pqr['cnt_est'], pqr['cnt_lo'], pqr['cnt_hi'], 2),
        'PQR_POST_LOG': f"+{pqr['post_log']:.3f}",

        'V1_LOG': f"{v1['log_est']:.4f}".replace('-', r'$-$'),
        'V1_CNT': f"{v1['cnt_est']:.2f}".replace('-', r'$-$'),
        'V1_TOP5_LOG': f"{100 * v1['top5_log_share']:.1f}",
        'V1_TOP5_CNT': f"{100 * v1['top5_cnt_share']:.1f}",

        'RUM_LOG': f"{rum_seas['log_est']:.4f}".replace('-', r'$-$'),
        'RUM_CNT': f"{rum_seas['cnt_est']:.2f}".replace('-', r'$-$'),
        'RUM_CNT_CI': _tex_ci(rum_seas['cnt_est'], rum_seas['cnt_lo'], rum_seas['cnt_hi'], 2),
        'RUM_POST_LOG': f"+{rum_seas['post_log']:.3f}",
        'RUM_POST_CNT': f"+{rum_seas['post_cnt']:.1f}",
        'RUM_COV_PRE': f"{rum_seas['cov_pre']:.3f}",

        'OLS_LOG': f"{ols_up['log_est']:.4f}".replace('-', r'$-$'),
        'OLS_CNT': f"{ols_up['cnt_est']:.2f}".replace('-', r'$-$'),
        'QR_LOG': f"{qr_ed['log_est']:.4f}".replace('-', r'$-$'),
        'QR_CNT': f"{qr_ed['cnt_est']:.2f}".replace('-', r'$-$'),
        'QR_CNT_CI': _tex_ci(qr_ed['cnt_est'], qr_ed['cnt_lo'], qr_ed['cnt_hi'], 2),
        'QR_PRE_LOG': f"{qr_ed['pre_log']:.3f}".replace('-', r'$-$'),
        'QR_POST_LOG': f"+{qr_ed['post_log']:.3f}",
        'QR_POST_CNT': f"+{qr_ed['post_cnt']:.1f}",
        'ACI_SYM_LOG': f"+{aci_sym['log_est']:.4f}",
        'ACI_SYM_CNT': f"{aci_sym['cnt_est']:.2f}".replace('-', r'$-$'),
        'ACI_ASYM_LOG': f"{aci_asym['log_est']:.4f}".replace('-', r'$-$'),
        'ACI_ASYM_CNT': f"{aci_asym['cnt_est']:.2f}".replace('-', r'$-$'),
        'ROLL_PIT_CNT': f"+{roll_pit['cnt_est']:.2f}",
        'CQR_CNT': f"+{cqr['cnt_est']:.2f}",
        'PID_CNT': f"+{pid['cnt_est']:.2f}",

        'PH_PRE_LOG_SHARE': f"{df_phase[df_phase.phase=='turn_peak'].log_gain_share_pct.iloc[0]:.1f}",
        'PH_SHO_LOG_SHARE': f"{df_phase[df_phase.phase=='shoulder'].log_gain_share_pct.iloc[0]:.1f}",
        'PH_STAB_LOG_SHARE': f"{df_phase[df_phase.phase=='stable'].log_gain_share_pct.iloc[0]:.1f}",
        'PH_PRE_CNT_SHARE': f"{df_phase[df_phase.phase=='turn_peak'].cnt_gain_share_pct.iloc[0]:.1f}",
        'PH_STAB_CNT_SHARE': f"{df_phase[df_phase.phase=='stable'].cnt_gain_share_pct.iloc[0]:.1f}",
        'PH_STAB_FLOOR_PCT': f"{df_phase[df_phase.phase=='stable'].floor_hit_pct.iloc[0]:.1f}",

        'AB_SEAS_LOG': f"{ab_map['Seasonal table only (exact WIS, no ED)']['log_est']:.4f}".replace('-', r'$-$'),
        'AB_SEAS_CNT': f"{ab_map['Seasonal table only (exact WIS, no ED)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'AB_SEAS_POST_LOG': f"+{ab_map['Seasonal table only (exact WIS, no ED)']['post_log']:.3f}",
        'AB_ED35_LOG': f"{ab_map['ED-sign only (0.35 up / 0.70 down)']['log_est']:.4f}".replace('-', r'$-$'),
        'AB_ED35_CNT': f"{ab_map['ED-sign only (0.35 up / 0.70 down)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'AB_ED30_LOG': f"{ab_map['ED-sign only (0.30 up / 0.70 down)']['log_est']:.4f}".replace('-', r'$-$'),
        'AB_ED30_CNT': f"{ab_map['ED-sign only (0.30 up / 0.70 down)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'AB_CONST_LOG': f"{ab_map['Constant lambda = 0.40 (no table, no ED)']['log_est']:.4f}".replace('-', r'$-$'),
        'AB_CONST_CNT': f"{ab_map['Constant lambda = 0.40 (no table, no ED)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'AB_NOFL_LOG': f"{ab_map['PSRA without zero-floor reflection']['log_est']:.4f}".replace('-', r'$-$'),

        'CHRON_POOL_LOG': f"{chron_pool['log_est']:.4f}".replace('-', r'$-$'),
        'CHRON_POOL_LOG_CI': _tex_ci(chron_pool['log_est'], chron_pool['log_lo'], chron_pool['log_hi'], 4),
        'CHRON_POOL_CNT': f"{chron_pool['cnt_est']:.2f}".replace('-', r'$-$'),
        'CHRON_POOL_CNT_CI': _tex_ci(chron_pool['cnt_est'], chron_pool['cnt_lo'], chron_pool['cnt_hi'], 2),
        'LOSO_POOL_LOG': f"{loso_pool['log_est']:.4f}".replace('-', r'$-$'),
        'LOSO_POOL_CNT': f"{loso_pool['cnt_est']:.2f}".replace('-', r'$-$'),
        'SENS_LOG_MIN': f"{df_sens['pooled_log'].min():.4f}".replace('-', r'$-$'),
        'SENS_LOG_MAX': f"{df_sens['pooled_log'].max():.4f}".replace('-', r'$-$'),
        'SENS_CNT_MIN': f"{df_sens['pooled_cnt'].min():.2f}".replace('-', r'$-$'),
        'SENS_CNT_MAX': f"{df_sens['pooled_cnt'].max():.2f}".replace('-', r'$-$'),

        'N_2026': f"{p26['n']:,}",
        'COV_2026': f"{p26['orig_cov']:.3f}",
        'US_2026_MED': f"{p26['us_hosp_med_2026_oct_dec']:,.0f}",
        'US_PAST_MED': f"{p26['us_hosp_med_2023_25_oct_dec']:,.0f}",
        'R26_PSRA_LOG': f"{r26['PSRA (raw, 2026-27)']['log_est']:.4f}".replace('-', r'$-$'),
        'R26_PSRA_LOG_CI': _tex_ci(r26['PSRA (raw, 2026-27)']['log_est'], r26['PSRA (raw, 2026-27)']['log_lo'], r26['PSRA (raw, 2026-27)']['log_hi'], 4),
        'R26_PSRA_CNT': f"+{r26['PSRA (raw, 2026-27)']['cnt_est']:.2f}",
        'R26_PSRA_CNT_CI': _tex_ci(r26['PSRA (raw, 2026-27)']['cnt_est'], r26['PSRA (raw, 2026-27)']['cnt_lo'], r26['PSRA (raw, 2026-27)']['cnt_hi'], 2),
        'R26_LVL_LOG': f"+{r26['PSRA + intensity guard (>1.5x cal-max)']['log_est']:.4f}",
        'R26_LVL_CNT': f"+{r26['PSRA + intensity guard (>1.5x cal-max)']['cnt_est']:.2f}",
        'R26_LVL_CNT_CI': _tex_ci(r26['PSRA + intensity guard (>1.5x cal-max)']['cnt_est'], r26['PSRA + intensity guard (>1.5x cal-max)']['cnt_lo'], r26['PSRA + intensity guard (>1.5x cal-max)']['cnt_hi'], 2),
        'R26_LVL_REV': f"{r26['PSRA + intensity guard (>1.5x cal-max)']['reverted_pct']:.0f}",
        'R26_COV_LOG': f"{r26['PSRA + coverage guard (recent >=0.97)']['log_est']:.4f}".replace('-', r'$-$'),
        'R26_COV_CNT': f"+{r26['PSRA + coverage guard (recent >=0.97)']['cnt_est']:.2f}",
        'R26_COV_REV': f"{r26['PSRA + coverage guard (recent >=0.97)']['reverted_pct']:.1f}",
        'R26_RUM_LOG': f"+{r26['Rumack seasonal PIT (2026-27)']['log_est']:.4f}",
        'R26_RUM_CNT': f"+{r26['Rumack seasonal PIT (2026-27)']['cnt_est']:.2f}",
        'G23_LVL_LOG': f"{g23['PSRA + intensity guard (2023-26)']['log_est']:.4f}".replace('-', r'$-$'),
        'G23_LVL_CNT': f"{g23['PSRA + intensity guard (2023-26)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'G23_COV_LOG': f"{g23['PSRA + coverage guard (2023-26)']['log_est']:.4f}".replace('-', r'$-$'),
        'G23_COV_CNT': f"{g23['PSRA + coverage guard (2023-26)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'G23_COV_REV': f"{g23['PSRA + coverage guard (2023-26)']['reverted_pct']:.1f}",
        'G23_MIN_RET': f"{min(lvl_log_ret, lvl_cnt_ret, cov_log_ret, cov_cnt_ret):.1f}",
        'G23_LVL_LOG_RET': f"{lvl_log_ret:.1f}",
        'G23_LVL_CNT_RET': f"{lvl_cnt_ret:.1f}",
        'G23_COV_LOG_RET': f"{cov_log_ret:.1f}",
        'G23_COV_CNT_RET': f"{cov_cnt_ret:.1f}",

        'LAG14_LOG': f"{lrt['PSRA (2023-26, 14-day ED lag)']['log_est']:.4f}".replace('-', r'$-$'),
        'LAG14_LOG_CI': _tex_ci(lrt['PSRA (2023-26, 14-day ED lag)']['log_est'], lrt['PSRA (2023-26, 14-day ED lag)']['log_lo'], lrt['PSRA (2023-26, 14-day ED lag)']['log_hi'], 4),
        'LAG14_CNT': f"{lrt['PSRA (2023-26, 14-day ED lag)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'LAG14_CNT_CI': _tex_ci(lrt['PSRA (2023-26, 14-day ED lag)']['cnt_est'], lrt['PSRA (2023-26, 14-day ED lag)']['cnt_lo'], lrt['PSRA (2023-26, 14-day ED lag)']['cnt_hi'], 2),
        'RT25_LOG': f"{lrt['PSRA (2025-26, real-time ED vintages)']['log_est']:.4f}".replace('-', r'$-$'),
        'RT25_CNT': f"{lrt['PSRA (2025-26, real-time ED vintages)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'FIN25_LOG': f"{lrt['PSRA (2025-26, revised final ED)']['log_est']:.4f}".replace('-', r'$-$'),
        'FIN25_CNT': f"{lrt['PSRA (2025-26, revised final ED)']['cnt_est']:.2f}".replace('-', r'$-$'),
        'RT_ED_MATCHED': f"{later_res['realtime_ed_matched_rows_2025']:,}",
        'RT_ED_AGREE': f"{later_res['realtime_ed_switch_agreement_pct']:.2f}",
    }
    (MAN / 'numbers.json').write_text(json.dumps(numbers, indent=2), encoding='utf-8')

    # Table 1: Diagnostic asymmetry
    t1 = Table(
        id='tab:diagnostic',
        file='tab_diagnostic',
        caption='Directional miss asymmetry for nominal 95% intervals in the FluSight ensemble (2023–26 subnational panel, n = 17,674).',
        panels=[
            Panel(
                colspec='lrrrr',
                header=[['Stratum', 'n', '95% coverage', 'Above upper', 'Below lower']],
                body=[
                    ['Peak-adjacent (all)', f"{diag['pre']['n']:,}", _f(diag['pre']['cov'], 3), f"{diag['pre']['above']:,}", str(diag['pre']['below'])],
                    ['\u2002Preceding week (d = \u22121)', f"{diag['pre_d_m1']['n']:,}", _f(diag['pre_d_m1']['cov'], 3), f"{diag['pre_d_m1']['above']:,}", str(diag['pre_d_m1']['below'])],
                    ['\u2002Peak week (d = 0)', f"{diag['pre_d_0']['n']:,}", _f(diag['pre_d_0']['cov'], 3), f"{diag['pre_d_0']['above']:,}", str(diag['pre_d_0']['below'])],
                    ['\u2002Following week (d = +1)', f"{diag['pre_d_p1']['n']:,}", _f(diag['pre_d_p1']['cov'], 3), f"{diag['pre_d_p1']['above']:,}", str(diag['pre_d_p1']['below'])],
                    ['Post-peak reversal', f"{diag['post']['n']:,}", _f(diag['post']['cov'], 3), str(diag['post']['above']), str(diag['post']['below'])],
                    ['Stable phase', f"{diag['stable']['n']:,}", _f(diag['stable']['cov'], 3), str(diag['stable']['above']), str(diag['stable']['below'])],
                    RULE,
                    ['Origin ED growth > 0.15', f"{diag['ed_gt_015']['n']:,}", f"{diag['ed_gt_015']['cov']:.3f} [{diag['ed_gt_015']['cov_lo']:.3f}, {diag['ed_gt_015']['cov_hi']:.3f}]", f"{diag['ed_gt_015']['above']:,}", str(diag['ed_gt_015']['below'])],
                    ['Origin ED growth in [\u22120.05, +0.05]', f"{diag['ed_near_0']['n']:,}", f"{diag['ed_near_0']['cov']:.3f} [{diag['ed_near_0']['cov_lo']:.3f}, {diag['ed_near_0']['cov_hi']:.3f}]", str(diag['ed_near_0']['above']), str(diag['ed_near_0']['below'])],
                ],
            )
        ],
        note='Peak-adjacent forecasts are issued at least 7 days before a local peak and target the peak week or either adjacent week. The bottom rows stratify solely by origin-observable ED visit growth (no retrospective peak labels), with 95% season \u00d7 reference-week cluster intervals.',
        generator='code/v2/make_v2_numbers_and_tables.py',
        data_sources=['results/v2/main_results.json'],
    )

    # Table 2: Main & same-panel baselines (13 arms)
    t2_body = []
    for _, row in df_base.iterrows():
        lbl = row['arm'].replace('w+/-3', 'w\u00b13').replace('PID scorecaster', 'Pinball tracker (PID proxy)')
        t2_body.append([
            lbl,
            _ci_str(row['log_est'], row['log_lo'], row['log_hi'], 4),
            _ci_str(row['cnt_est'], row['cnt_lo'], row['cnt_hi'], 2),
            _f(row['pre_log'], 3, signed=True),
            _f(row['post_log'], 3, signed=True),
            _f(row['cov_pre'], 3),
        ])
    t2 = Table(
        id='tab:main',
        file='tab_main',
        caption='Same-panel comparison on 17,674 FluSight ensemble forecasts (2023–26, dual-scale WIS changes relative to original).',
        panels=[
            Panel(
                colspec='lrrrrr',
                header=[['Method', 'Log-WIS \u0394 [95% CI]', 'Count-WIS \u0394 [95% CI]', 'Pre-peak log \u0394', 'Post-peak log \u0394', 'Pre-peak cov.']],
                body=t2_body,
            )
        ],
        note='Negative WIS change indicates improvement over the original ensemble (baseline log-WIS 0.324, count-WIS 65.16, peak-adjacent 95% coverage 0.504). Intervals are 95% percentile intervals from 5,000 season \u00d7 reference-week cluster bootstrap draws.',
        size='footnotesize',
        tabcolsep=3.2,
        generator='code/v2/make_v2_numbers_and_tables.py',
        data_sources=['results/v2/baselines_table.csv'],
    )

    # Table 3: Per-season, strict chronological causality, and 5-phase decomposition
    t3_pa_body = []
    for _, row in df_season.iterrows():
        t3_pa_body.append([
            row['season'].replace('-', '–'),
            'LOSO (2 other seasons)',
            _ci_str(row['psra_log'], row['psra_log_lo'], row['psra_log_hi'], 4),
            _ci_str(row['psra_cnt'], row['psra_cnt_lo'], row['psra_cnt_hi'], 2),
            _f(row['psra_qr_log'], 4, signed=True),
            _f(row['v1_log'], 4, signed=True),
        ])
    t3_pa_body.append(RULE)
    for _, row in df_chron.iterrows():
        if row['variant'] in ('PSRA-chron', 'PSRA-LOSO') and row['season'] in ('2024-25', '2025-26', '2024-26 pooled'):
            t3_pa_body.append([
                row['season'].replace('-', '–'),
                row['eval_mode'].replace('2023-24', '2023–24').replace('2024-25', '2024–25'),
                _ci_str(row['log_est'], row['log_lo'], row['log_hi'], 4),
                _ci_str(row['cnt_est'], row['cnt_lo'], row['cnt_hi'], 2),
                '—', '—',
            ])

    ph_lbl = {
        'turn_peak': 'Peak-adjacent',
        'shoulder': 'Shoulder',
        'post_peak': 'Post-peak reversal',
        'stable': 'Stable',
        'turn_trough': 'Trough-adjacent',
    }
    t3_pb_body = []
    for _, row in df_phase.iterrows():
        t3_pb_body.append([
            ph_lbl[row['phase']],
            f"{int(row['n']):,} ({row['row_share_pct']:.1f}%)",
            _f(row['d_log'], 4, signed=True),
            f"{_f(row['log_gain_share_pct'], 1, signed=True)}%",
            _f(row['d_cnt'], 2, signed=True),
            f"{_f(row['cnt_gain_share_pct'], 1, signed=True)}%",
            f"{row['lam_mean']:.3f}",
            f"{row['floor_hit_pct']:.1f}%",
        ])

    t3 = Table(
        id='tab:season_phase',
        file='tab_season_phase',
        caption='Seasonal consistency, strict chronological causality, and five-phase gain decomposition for PSRA.',
        panels=[
            Panel(
                title='A. Per-season LOSO and strictly chronological (past-seasons-only) evaluation',
                colspec='llrrrr',
                header=[['Season', 'Calibration', 'PSRA log \u0394 [95% CI]', 'PSRA count \u0394 [95% CI]', 'PSRA-QR log \u0394', 'v1 log \u0394']],
                body=t3_pa_body,
            ),
            Panel(
                title='B. Five-phase contribution breakdown for PSRA (n = 17,674)',
                colspec='lrrrrrrr',
                header=[['Phase', 'n (share)', 'Log \u0394', 'Log gain share', 'Count \u0394', 'Count gain share', 'Mean \u03bb', 'Zero-floor rate']],
                body=t3_pb_body,
            ),
        ],
        note='In Panel A, strict chronological calibration trains only on completed prior seasons (< test season). In Panel B, positive gain shares denote contributions to net WIS reduction.',
        size='footnotesize',
        tabcolsep=3.2,
        generator='code/v2/make_v2_numbers_and_tables.py',
        data_sources=['results/v2/per_season.csv', 'results/v2/chronological.csv', 'results/v2/phase_decomp.csv'],
    )

    # Table 4: Bidirectional ablation
    t4_body = []
    for _, row in df_ab.iterrows():
        t4_body.append([
            row['variant'].replace('lambda', '\u03bb'),
            _ci_str(row['log_est'], row['log_lo'], row['log_hi'], 4),
            _ci_str(row['cnt_est'], row['cnt_lo'], row['cnt_hi'], 2),
            _f(row['pre_log'], 3, signed=True),
            _f(row['post_log'], 3, signed=True),
            _f(row['stab_log'], 3, signed=True),
        ])
    t4 = Table(
        id='tab:ablation',
        file='tab_ablation',
        caption='Bidirectional component ablation and operator diagnostics on the 2023–26 ensemble panel (n = 17,674).',
        panels=[
            Panel(
                colspec='lrrrrr',
                header=[['Specification', 'Log-WIS \u0394 [95% CI]', 'Count-WIS \u0394 [95% CI]', 'Pre-peak log \u0394', 'Post-peak log \u0394', 'Stable log \u0394']],
                body=t4_body,
            )
        ],
        note='Removes each component independently: seasonal calendar residual table alone (no ED switch), ED-growth sign switch alone (fixed constants, no seasonal table), constant baseline, and naive reallocation without upper reflection of zero-floored lower tails.',
        size='footnotesize',
        tabcolsep=3.2,
        generator='code/v2/make_v2_numbers_and_tables.py',
        data_sources=['results/v2/ablation.csv'],
    )

    # Table 5: 2026-27 check, shift safeguards, lag-14, real-time ED vintages
    def _clean_t5_lbl(s: str) -> str:
        return (s.replace('>=', '\u2265')
                 .replace('1.5x', '1.5\u00d7')
                 .replace('2026-27', '2026–27')
                 .replace('2023-26', '2023–26')
                 .replace('2025-26', '2025–26'))

    t5_pa = []
    for item in later_res['results_2026']:
        rev = f"{item['reverted_pct']:.1f}%" if 'reverted_pct' in item else '0.0%'
        t5_pa.append([
            _clean_t5_lbl(item['label']),
            rev,
            _ci_str(item['log_est'], item['log_lo'], item['log_hi'], 4),
            _ci_str(item['cnt_est'], item['cnt_lo'], item['cnt_hi'], 2),
            f"{item['cov_new']:.3f}",
        ])
    t5_pa.append(RULE)
    for item in later_res['guards_2023_26']:
        rev = f"{item['reverted_pct']:.1f}%" if 'reverted_pct' in item else '0.0%'
        t5_pa.append([
            _clean_t5_lbl(item['label']),
            rev,
            _ci_str(item['log_est'], item['log_lo'], item['log_hi'], 4),
            _ci_str(item['cnt_est'], item['cnt_lo'], item['cnt_hi'], 2),
            f"{item['cov_new']:.3f}",
        ])

    t5_pb = []
    for item in later_res['lag_and_realtime']:
        t5_pb.append([
            _clean_t5_lbl(item['label']),
            f"{item['n']:,} ({item['weeks']} wk)",
            _ci_str(item['log_est'], item['log_lo'], item['log_hi'], 4),
            _ci_str(item['cnt_est'], item['cnt_lo'], item['cnt_hi'], 2),
        ])

    t5 = Table(
        id='tab:2026_realtime',
        file='tab_2026_realtime',
        caption='Early 2026–27 generalization with causal shift safeguards, 14-day ED lag sensitivity, and real-time ED vintage replay.',
        panels=[
            Panel(
                title='A. 2026–27 nine-week check (n = 1,560; original cov. 0.987) and 2023–26 guard impact (n = 17,674)',
                colspec='lrrrr',
                header=[['Method / safeguard', 'Reverted', 'Log-WIS \u0394 [95% CI]', 'Count-WIS \u0394 [95% CI]', 'Cov.']],
                body=t5_pa,
            ),
            Panel(
                title='B. Double-lagged ED (14 days) and 28 real-time ED vintage snapshots in 2025–26 (96.09% switch agreement)',
                colspec='lrrr',
                header=[['Data stream / horizon', 'Panel size', 'Log-WIS \u0394 [95% CI]', 'Count-WIS \u0394 [95% CI]']],
                body=t5_pb,
            ),
        ],
        note='The intensity guard reverts to original intervals when lagged US admissions exceed 1.5\u00d7 the calibration-window maximum; the coverage guard reverts when trailing 28-day observed 95% coverage is at least 0.97. Both guards are strictly origin-causal (requiring prospective validation with frozen thresholds on future seasons).',
        size='footnotesize',
        tabcolsep=3.2,
        generator='code/v2/make_v2_numbers_and_tables.py',
        data_sources=['results/v2/later_2026_and_realtime.json'],
    )

    tl.write_tables([t1, t2, t3, t4, t5], TEX_DIR, HTML_DIR, manifest_extra={'pipeline': 'v2'})
    _finalize_tex_math(TEX_DIR, uniform_width_files={'tab_season_phase.tex', 'tab_2026_realtime.tex'})
    print(f'Wrote {len(numbers)} numbers and 5 tables cleanly to {MAN}')


if __name__ == '__main__':
    main()
