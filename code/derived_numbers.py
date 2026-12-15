"""Derived quantities used by \\nm{x|name}; every one is computed from saved result files."""
import numpy as np
import pandas as pd

from make_manuscript_numbers import MINUS, csv, derived, fmt, js


def _pm():
    d = csv('rev_per_model_rebuilt')
    d['rel_ls'] = 100 * d.dWIS_ls / d.wis0
    d['rel_add'] = 100 * d.dWIS_add / d.wis0
    return d


@derived('xm_ls_improved')
def _():
    return str(int((_pm().dWIS_ls < 0).sum()))


@derived('xm_add_improved')
def _():
    return str(int((_pm().dWIS_add < 0).sum()))


@derived('xm_ls_cov_improved')
def _():
    return str(int((_pm().dCOV_ls > 0).sum()))


@derived('xm_add_cov_improved')
def _():
    return str(int((_pm().dCOV_add > 0).sum()))


@derived('xm_ls_median')
def _():
    return fmt(_pm().rel_ls.median(), 'q1')


@derived('xm_add_median')
def _():
    return fmt(_pm().rel_add.median(), 'q1')


@derived('xm_n')
def _():
    return str(len(_pm()))


@derived('xm_n_loader_affected')
def _():
    d = csv('per_model_vs_authors')
    return str(int((~d.identical).sum()))


@derived('focal_prepeak_cov')
def _():
    r = csv('exp1_table12')
    r = r[r.arm == 'ed_accel_upper'].iloc[0]
    return fmt(r.turn_peak_cov, 'f3')


@derived('focal_gap_closed')
def _():
    r = csv('exp1_table12')
    r = r[r.arm == 'ed_accel_upper'].iloc[0]
    c0 = js('rev_summary')['turn_peak']['orig']['cov95']
    return fmt((r.turn_peak_cov - c0) / (0.95 - c0), 'p0')


@derived('xm_other')
def _():
    return str(len(_pm()) - 2)


def _models71():
    d = csv('exp2_per_model')
    return d[d['qualifying_71'].astype(str).str.lower() == 'true']


@derived('xm_model_ci_neg')
def _():
    d = _models71()
    return str(int((pd.to_numeric(d['ed_accel_upper__rel_hi'], errors='coerce') < 0).sum()))


@derived('xm_model_ci_pos')
def _():
    d = _models71()
    return str(int((pd.to_numeric(d['ed_accel_upper__rel_lo'], errors='coerce') > 0).sum()))


@derived('qr_maxdiff')
def _():
    return fmt(max(r['max_abs_coef_diff'] for r in js('exp5_declaration_and_checks')['qr_exact_check']), 'f3')


@derived('xm_ls_median_abs')
def _():
    return fmt(_pm().dWIS_ls.median(), 's1')


@derived('xm_add_median_abs')
def _():
    return fmt(_pm().dWIS_add.median(), 's1')


def _events():
    e = csv('events')
    return e[(e.season.between(2023, 2025)) & (e.location != 'US')]


@derived('n_events')
def _():
    return str(len(_events()))


@derived('n_peaks')
def _():
    return str(int((_events().type == 'peak').sum()))


@derived('n_troughs')
def _():
    return str(int((_events().type == 'trough').sum()))


@derived('us_row_share')
def _():
    us = js('us_series')
    n_sub = js('gate')['n']
    return fmt(us['n'] / (us['n'] + n_sub), 'p1')


@derived('us_wis_share')
def _():
    us = js('us_series')
    n_sub = js('gate')['n']
    a, b = us['n'] * us['pooled']['wis'], n_sub * js('gate')['orig_wis']
    return fmt(a / (a + b), 'p1')


# ---- week concentration / timing (exp6) and extra checks (exp7) ----
def _e6():
    return js('exp6_concentration')


@derived('wk_top5')
def _():
    return fmt(_e6()['top5_share'], 'p0')


@derived('wk_top10')
def _():
    return fmt(_e6()['top10_share'], 'p0')


@derived('wk_top1')
def _():
    return fmt(_e6()['top1pct_rows_share'], 'p0')


def _lk(k):
    for r in _e6()['leave_k']:
        if r['k_dropped'] == k:
            return r
    raise KeyError(k)


@derived('wk_leave3')
def _():
    return fmt(_lk(3)['mean_delta'], 's2')


@derived('wk_leave5')
def _():
    return fmt(_lk(5)['mean_delta'], 's2')


@derived('wk_leave10')
def _():
    return fmt(_lk(10)['mean_delta'], 's2')


@derived('wk_n_rows_after10')
def _():
    return fmt(_lk(10)['n_rows'], 'n0')


@derived('wk_triggered_improved')
def _():
    return str(int(_e6()['triggered_improved']))


@derived('wk_triggered_worsened')
def _():
    return str(int(_e6()['triggered_worsened']))


@derived('wk_triggered_median')
def _():
    return fmt(_e6()['triggered_median'], 's2')


@derived('wk_triggered_mean')
def _():
    return fmt(_e6()['triggered_mean'], 's1')


@derived('wk_signflip_p')
def _():
    return fmt(_e6()['signflip_p'], 'f4')


@derived('wk_wild_p')
def _():
    return fmt(_e6()['wild_cluster_p'], 'f4')


@derived('wk_lead_med')
def _():
    return fmt(_e6()['timing']['lead_days_median_triggered'], 'f0')


@derived('wk_lead_q25')
def _():
    return fmt(_e6()['timing']['lead_days_q25_triggered'], 'f0')


@derived('wk_lead_q75')
def _():
    return fmt(_e6()['timing']['lead_days_q75_triggered'], 'f0')


@derived('wk_hit_rate')
def _():
    return fmt(_e6()['timing']['peak_event_hit_rate'], 'p0')


@derived('wk_peak_events_hit')
def _():
    return str(int(_e6()['timing']['n_peak_events_any_trigger']))


@derived('wk_peak_events_n')
def _():
    return str(int(_e6()['timing']['n_peak_events_with_prepeak_rows']))


@derived('ev_grid_min')
def _():
    d = csv('exp7_event_grid')
    return fmt(d.prepeak_cov95.min(), 'f3')


@derived('ev_grid_max')
def _():
    d = csv('exp7_event_grid')
    return fmt(d.prepeak_cov95.max(), 'f3')


@derived('ev_grid_n')
def _():
    d = csv('exp7_event_grid')
    return str(int(len(d)))


@derived('bh_delta')
def _():
    return fmt(js('exp7_extras')['m2_per_horizon_b']['per_horizon_b_mean_delta'], 's2')


@derived('miss_rows_n')
def _():
    return str(int(js('exp7_extras')['m4_missing_truth_ensemble_rows']))


def _phase_contrib():
    d = csv('exp1_arm_stats')
    d = d[(d.arm == 'ed_accel_upper') & (d.metric == 'd_wis') & (d.scheme == 'week') & (d.scope.str.startswith('phase:'))].copy()
    d['contrib'] = d['n'] * d['est']
    tot = d['contrib'].sum()
    return {r['scope'].replace('phase:', ''): r['contrib'] / tot for _, r in d.iterrows()}


@derived('ph_share_pre')
def _():
    return fmt(_phase_contrib()['turn_peak'], 'p0')


@derived('ph_share_stable')
def _():
    return fmt(_phase_contrib()['stable'], 'p0')


@derived('ph_share_shoulder')
def _():
    return fmt(_phase_contrib()['shoulder'], 'p0')


@derived('ph_share_post')
def _():
    return fmt(_phase_contrib()['post_peak'], 'p0')


@derived('wk_triggered_n')
def _():
    return fmt(_e6()['triggered_n'], 'n0')
