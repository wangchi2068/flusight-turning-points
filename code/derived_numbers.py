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
