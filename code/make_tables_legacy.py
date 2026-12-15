#!/usr/bin/env python3
"""Regenerate the descriptive tables of the original manuscript from results/*.json|csv only.

Usage:  python3 code/make_tables_legacy.py <RUN>

Writes   <RUN>/tables/<stem>.tex  (+ manifest.json, merged by tablelib.write_tables)
         <RUN>/tables_html/<stem>.html
         results/revision/legacy_table_audit.csv   (cell-by-cell comparison with manuscript/paper-6.tex)

Every number in a generated table is formatted from a raw value read from a result file.  The old manuscript
(manuscript/paper-6.tex, read-only) is parsed only for the audit: its numeric tokens are compared with the
generated ones, and the result file always wins.  Cells whose number is in no result file are written as an
em dash and listed in the audit with the note 'not in results'.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tablelib import C, Panel, RULE, Sub, Table, write_tables  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / 'results'
OLD_TEX = REPO / 'manuscript' / 'paper-6.tex'
AUDIT_CSV = RES / 'revision' / 'legacy_table_audit.csv'
GEN = 'code/make_tables_legacy.py'

MINUS = '\u2212'
DASH = '\u2014'
EN = '\u2013'
BOOT_SENTENCE = ('Intervals use the season \u00d7 jurisdiction cluster bootstrap, which treats jurisdictions '
                 'of the same season as independent and is therefore anti-conservative; dependence-robust intervals '
                 'for the focal rule are reported in Tables 13 and 14.')
BOOT_SHORT = 'These season \u00d7 jurisdiction intervals are anti-conservative (see the note to Table 4).'


# ----------------------------------------------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------------------------------------------
def J(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


def CSV(name, **kw):
    return pd.read_csv(RES / name, **kw)


S = J('rev_summary.json')
T4 = J('table4.json')
CA = J('causal_aci.json')
CT = J('causal_aci_tables.json')
G = J('gate.json')
SENS = J('sensitivity.json')
EXTRA = J('rev2_extra.json')
LED = J('leading_ed.json')
VS = J('vintage_sensitivity.json')
RX = J('robustness_extra.json')
US = J('us_series.json')
EVS = J('event_sensitivity.json')
REGEN = J('data_prep/results_regeneration_compare.json')
ED_MANIFEST = J('data_prep/vintages_ed_manifest.json')
DECOMP = CSV('rev2_decomp.csv')
LAM = CSV('rev2_lambda.csv')
GATE_CSV = CSV('rev2_gate.csv')
EVENTS = CSV('events.csv', dtype={'location': str})
OLD = OLD_TEX.read_text(encoding='utf-8')


# ----------------------------------------------------------------------------------------------------------------
# number formatting and the audit registry
# ----------------------------------------------------------------------------------------------------------------
def _fixed(x: float, d: int) -> str:
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        body = s[1:]
        return body if not body.strip('0.') else MINUS + body
    return s


def f(x, d):
    return _fixed(x, d)


def sg(x, d):
    s = _fixed(x, d)
    return s if s.startswith(MINUS) or not s.strip('0.') else '+' + s


def th(x, d=0):
    s = f'{x:,.{d}f}'
    return MINUS + s[1:] if s.startswith('-') else s


def pc(x, d=1):
    return f'{100 * x:.{d}f}%'


def season_label(s):
    s = int(s)
    return f'{s}{EN}{str(s + 1)[-2:]}'


AUDIT_ROWS: list[dict] = []      # filled by finalize_audit()
REG: dict[str, list] = {}        # table id -> list of registered rows
EXTRA_AUDIT: list[dict] = []     # note statistics and text contradictions


def R(tid, label, specs, old=True, old_tokens=None):
    """Format one table row and register it for the audit.

    specs: list of (col, value, decimals, style).  style: f fixed, s signed, k thousands, p percent (value is a
    fraction), ps signed percent points of a fraction, pp already-percent number; value None -> em dash and
    'not in results'.  Returns the list of formatted strings in spec order.
    """
    out, items = [], []
    for col, val, d, style in specs:
        if val is None:
            out.append(DASH)
            items.append((col, None, d, style))
            continue
        if style == 'f':
            out.append(f(val, d)); audit_v = val
        elif style == 's':
            out.append(sg(val, d)); audit_v = val
        elif style == 'k':
            out.append(th(val, d)); audit_v = val
        elif style == 'p':
            out.append(pc(val, d)); audit_v = 100 * val
        elif style == 'ps':
            out.append(('+' if val >= 0 else MINUS) + f'{abs(100 * val):.{d}f}%'); audit_v = 100 * val
        elif style == 'pp':
            out.append(f'{val:.{d}f}%'); audit_v = val
        elif style == 'spp':
            out.append(sg(val, d) + '%'); audit_v = val
        else:
            raise ValueError(style)
        items.append((col, audit_v, d, style))
    REG.setdefault(tid, []).append({'label': label, 'items': items, 'old': old, 'old_tokens': old_tokens})
    return out


def ci_str(lo, hi, d, signed=True):
    g = sg if signed else f
    return f'[{g(lo, d)}, {g(hi, d)}]'


# ----------------------------------------------------------------------------------------------------------------
# parsing of the old manuscript (audit only)
# ----------------------------------------------------------------------------------------------------------------
NUM_RE = re.compile(r'(?<![A-Za-z0-9.])([+\-]?)(\d+(?:,\d{3})*(?:\.\d+)?)')


def old_block(tid):
    for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}', OLD, re.S):
        if f'\\label{{{tid}}}' in m.group(0):
            return m.group(0)
    raise KeyError(tid)


def tokens(text):
    """Numeric tokens (value, decimals, literal) of a LaTeX fragment; signs kept, thousands separators removed."""
    t = text.replace('\\%', '%').replace('$', '').replace('\\,', '')
    t = re.sub(r'\\(?:texttt|mbox|emph|textbf)\{([^{}]*)\}', r'\1', t)
    out = []
    for sign, num in NUM_RE.findall(t):
        lit = num.replace(',', '')
        d = len(lit.split('.')[1]) if '.' in lit else 0
        v = float(lit)
        if sign == '-':
            v = -v
        out.append((v, d, sign + num))
    return out


def old_rows(tid, nlabel, tabs=None):
    """Body rows of the tabulars of the old table as lists of numeric tokens (after nlabel label cells).

    nlabel: int, or list with one entry per tabular; tabs: optional list of tabular indices to use."""
    rows = []
    bodies = re.findall(r'\\begin\{tabular\}[^\n]*\n(.*?)\\end\{tabular\}', old_block(tid), re.S)
    for ti, body in enumerate(bodies):
        if tabs is not None and ti not in tabs:
            continue
        nl = nlabel[ti] if isinstance(nlabel, list) else nlabel
        seen_mid, buf = False, ''
        for line in body.splitlines():
            ls = line.strip()
            if not seen_mid:
                if ls.startswith('\\midrule'):
                    seen_mid = True
                continue
            if ls.startswith('\\bottomrule'):
                break
            if ls.startswith(('\\midrule', '\\cmidrule', '\\addlinespace')) or not ls:
                continue
            buf += ' ' + ls
            if not ls.endswith('\\\\'):
                continue
            row, buf = buf.strip()[:-2], ''
            if '&' not in row and row.startswith('\\multicolumn'):
                continue                                   # sub-heading row
            cells = row.split('&')
            rows.append(sum((tokens(c) for c in cells[nl:]), []))
    return rows


def compare(tid, nlabel, tabs=None, extra_old=0):
    """Pair registered rows with old rows in order and record every numeric token.

    Registered rows flagged old=False are new rows without counterpart; rows with explicit old_tokens (aligned to
    their items, None = no old counterpart) are compared against those instead of the next old row."""
    seq = [r for r in REG[tid] if r['old'] and r['old_tokens'] is None]
    old = old_rows(tid, nlabel, tabs)
    if len(seq) != len(old):
        print(f'  !! {tid}: {len(seq)} registered rows vs {len(old)} old rows', file=sys.stderr)
    it = iter(old)
    for r in REG[tid]:
        if not r['old']:
            record_row(tid, r, [None] * len(r['items']))
        elif r['old_tokens'] is not None:
            record_row(tid, r, r['old_tokens'])
        else:
            record_row(tid, r, next(it, []))


def fmt_new(v, d, od=0):
    if d == 0 and od == 0 and float(v).is_integer():
        return f'{v:.0f}'
    return f'{v:.{max(d, od, 3)}f}'


def record_row(tid, r, old_tokens):
    items = r['items']
    if len(items) != len(old_tokens):
        AUDIT_ROWS.append(dict(table_id=tid, row_label=r['label'], col_label='*', old_value=len(old_tokens),
                               new_value=len(items), match=False, note='token count differs'))
    for (col, v, d, _), tok in zip(items, old_tokens):
        if tok is None:
            if v is not None:
                AUDIT_ROWS.append(dict(table_id=tid, row_label=r['label'], col_label=col, old_value='', new_value=fmt_new(v, d),
                                       match='', note='new value, not in the old table'))
            continue
        ov, od, lit = tok
        if v is None:
            AUDIT_ROWS.append(dict(table_id=tid, row_label=r['label'], col_label=col, old_value=lit, new_value='',
                                   match=False, note='not in results'))
            continue
        ok = abs(v - ov) <= 0.5 * 10 ** (-od) * 1.0000001
        AUDIT_ROWS.append(dict(table_id=tid, row_label=r['label'], col_label=col, old_value=lit,
                               new_value=fmt_new(v, d, od), match=bool(ok), note=''))


def note_check(tid, desc, new, d, old_pattern, scale_note='', whole=False, kind='note'):
    """Compare a statistic quoted in a table note with the old note (pattern with one numeric group)."""
    blk = OLD if whole else old_block(tid)
    m = re.search(old_pattern, blk)
    old_v = tokens(m.group(1))[0][0] if m else None
    od = tokens(m.group(1))[0][1] if m else d
    ok = (old_v is not None) and abs(new - old_v) <= 0.5 * 10 ** (-od) * 1.0000001
    EXTRA_AUDIT.append(dict(table_id=tid, row_label=kind, col_label=desc, old_value='' if old_v is None else old_v,
                            new_value=f'{new:.{max(d, od, 3)}f}', match=bool(ok),
                            note=scale_note if ok else (scale_note or 'old manuscript differs' if m else 'old statement not found')))


def text_issue(tid, where, old, new, note):
    EXTRA_AUDIT.append(dict(table_id=tid, row_label='text', col_label=where, old_value=old, new_value=new,
                            match=False, note=note))


# ----------------------------------------------------------------------------------------------------------------
# constants shared by several tables
# ----------------------------------------------------------------------------------------------------------------
PH = ['turn_peak', 'post_peak', 'turn_trough', 'stable']
N = {p: S[p]['n'] for p in PH}
N['shoulder'] = int(DECOMP[(DECOMP.phase == 'shoulder') & (DECOMP.variant == 'orig')].n.iloc[0])
N_ALL = G['n']
assert sum(N.values()) == N_ALL, 'phase sizes do not add up to the panel size'
SEASONS = ['2023', '2024', '2025']
B_BOOT = T4['B']
ORIG_PRE = S['turn_peak']['orig']
ONLINE = 'Online scale update (single-level, ACI-like)'
FOCAL = '<code>ED-accel + upper-tail</code>'
SAMPLE_NOTE = 'Samples are those of Table 1 (subnational panel, ensemble).'
tables: list[Table] = []


def P_(colspec, header, body, title=None):
    """Panel with a single flat header row accepted (tablelib wants a list of rows)."""
    if header and not isinstance(header[0], list):
        header = [header]
    return Panel(colspec, header, body, title=title)


# ----------------------------------------------------------------------------------------------------------------
# tab:phases
# ----------------------------------------------------------------------------------------------------------------
def build_phases():
    tid = 'tab:phases'
    ev_src = (REPO / 'code' / 'events.py').read_text(encoding='utf-8')
    m = re.search(r'def build_events\(truth, prominence=([\d.]+), distance=(\d+)\)', ev_src)
    prom, dist = float(m.group(1)), int(m.group(2))
    sub = EVENTS[(EVENTS.season.between(2023, 2025)) & (EVENTS.location != 'US')]
    n_pk, n_tr = int((sub.type == 'peak').sum()), int((sub.type == 'trough').sum())
    allj = EVENTS[EVENTS.season.between(2023, 2025)]
    n_all_ev = len(allj)
    n_us_pk = int(((allj.location == 'US') & (allj.type == 'peak')).sum())
    n_juris = allj.location.nunique()
    defs = {
        'turn_peak': ('Pre-peak turning point', 'target within 1 week of a peak; issued \u2265 7 days before it'),
        'post_peak': ('Post-peak reversal', 'target 1\u20133 weeks after a peak; issued no earlier than 7 days before it '
                      '(excluding pre-peak rows)'),
        'turn_trough': ('Trough turning point', 'target within 1 week of a trough; issued \u2265 7 days before it'),
        'stable': ('Stable phase', 'target \u2265 4 weeks from any event'),
        'shoulder': ('Shoulder (gating only)', 'within 4 weeks of an event; outside the three event classes'),
    }
    body = []
    for p in ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']:
        body.append([defs[p][0], defs[p][1]] + R(tid, defs[p][0], [('n', N[p], 0, 'k')]))
    body.append(RULE)
    lab = 'Total scored ensemble forecasts, subnational'
    body.append([lab, ''] + R(tid, lab, [('n', N_ALL, 0, 'k')]))
    lab = 'Events detected, subnational (peaks / troughs)'
    c = R(tid, lab, [('events', n_pk + n_tr, 0, 'k'), ('peaks', n_pk, 0, 'k'), ('troughs', n_tr, 0, 'k')])
    body.append([lab, '', f'{c[0]} ({c[1]} / {c[2]})'])
    sb = J('data_prep/scoring_table_build.json')
    text_issue(tid, 'Scored forecasts, all 144 models, subnational', '668,633 (144 models)',
               f"rebuilt scoring table: {sb['rows_final']:,} rows, {sb['models']} models (all seasons incl. 2021-22 and "
               '2026-27, all locations; not comparable)',
               'not in results: no result file holds the all-model row count of the three complete subnational seasons; '
               'cell left as em dash')
    note = (f'Events are extrema of the 3-week centred moving average of weekly hospital admissions, with topographic '
            f'prominence (SciPy <code>find_peaks</code>) at least {prom * 100:.0f}% of the seasonal range and at least '
            f'{dist} weeks between extrema of the same type. Across all {n_juris} jurisdictions {n_all_ev} events are '
            f'detected, of which {n_us_pk} peaks belong to the US national series. Together the five phase classes '
            f'partition all {N_ALL:,} scored ensemble forecasts of the subnational panel; shoulder forecasts enter only '
            f'the all-phase gating and ED-gated evaluations. The US national series is excluded from the main panel.')
    note_check(tid, 'events, all jurisdictions', n_all_ev, 0, r'Across all \d+ jurisdictions (\d+) events')
    note_check(tid, 'US peaks', n_us_pk, 0, r'of which (\d+) peaks belong')
    note_check(tid, 'jurisdictions', n_juris, 0, r'Across all (\d+) jurisdictions')
    p = P_('lp{0.42\\linewidth}r', ['Phase', 'Definition', '<i>n</i>'], body)
    tables.append(Table(tid, 'tab_phases',
                        'Turning-point phases and the number of ensemble forecasts in each phase of the subnational panel.',
                        [p], note, size='footnotesize', tabcolsep=4.0, generator=GEN,
                        data_sources=['results/rev_summary.json', 'results/rev2_decomp.csv', 'results/gate.json',
                                      'results/events.csv', 'results/data_prep/scoring_table_build.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:main
# ----------------------------------------------------------------------------------------------------------------
def build_main():
    tid = 'tab:main'
    pk = S['turn_peak']
    mult = DECOMP[(DECOMP.phase == 'turn_peak') & (DECOMP.variant == 'mult_amp')].iloc[0]
    on = CA['scalar_0.05']['turn_peak']
    on_w90 = CT['scalar_0.05']['turn_peak']['w90']
    wis0 = ORIG_PRE['wis']
    arms = [
        ('Original', ORIG_PRE['cov95'], ORIG_PRE['wis'], ORIG_PRE['w90'], ORIG_PRE['lwis']),
        ('Fixed-width shift, additive', pk['addshift']['cov95'], pk['addshift']['wis'], pk['addshift']['w90'], pk['addshift']['lwis']),
        ('Fixed-width shift, multiplicative', mult['cov'], mult['wis'], mult['w90'], mult['lwis']),
        ('Log-location shift', pk['logshift']['cov95'], pk['logshift']['wis'], pk['logshift']['w90'], pk['logshift']['lwis']),
        ('Log-scale rescaling', pk['logscale']['cov95'], pk['logscale']['wis'], pk['logscale']['w90'], pk['logscale']['lwis']),
        ('Log-location + scale', pk['logboth']['cov95'], pk['logboth']['wis'], pk['logboth']['w90'], pk['logboth']['lwis']),
        (f'{ONLINE}, \u03b3 = 0.05', on['cov'], on['wis'], on_w90, on['lwis']),
    ]
    body = []
    for name, cov, wis, w90, lw in arms:
        dw = None if name == 'Original' else 100 * (wis / wis0 - 1)
        cells = R(tid, name, [('95% coverage', cov, 3, 'f'), ('Mean WIS', wis, 1, 'f')] +
                  ([('\u0394WIS (%)', dw, 1, 'spp')] if dw is not None else []) +
                  [('90% width', w90, 0, 'k'), ('Log WIS', lw, 3, 'f')])
        if dw is None:
            cells.insert(2, DASH)
        body.append([name] + cells)
    pA = P_('lrrrrr', ['Correction', '95% coverage', 'Mean WIS', '\u0394WIS (%)', '90% width', 'Log WIS'], body,
               title=f'A. Pre-peak turning points (<i>n</i> = {S["turn_peak"]["n"]:,})')
    # panel B
    hdr = [['', C('Original', 2, 'c', True), C('Fixed-width', 2, 'c', True), C('Log-location', 2, 'c', True),
            C('Online scale', 2, 'c', True)],
           ['Phase'] + ['Cov.', 'WIS'] * 4]
    names = [('Pre-peak', 'turn_peak'), ('Post-peak', 'post_peak'), ('Trough', 'turn_trough'), ('Stable', 'stable')]
    body = []
    for lab, ph in names:
        specs = [('Original cov.', S[ph]['orig']['cov95'], 3, 'f'), ('Original WIS', S[ph]['orig']['wis'], 1, 'f'),
                 ('Fixed-width cov.', S[ph]['addshift']['cov95'], 3, 'f'), ('Fixed-width WIS', S[ph]['addshift']['wis'], 1, 'f'),
                 ('Log-location cov.', S[ph]['logshift']['cov95'], 3, 'f'), ('Log-location WIS', S[ph]['logshift']['wis'], 1, 'f'),
                 ('Online scale cov.', CA['scalar_0.05'][ph]['cov'], 3, 'f'), ('Online scale WIS', CA['scalar_0.05'][ph]['wis'], 1, 'f')]
        body.append([lab] + R(tid, lab, specs))
    pB = P_('lrrrrrrrr', hdr, body, title='B. Coverage (Cov.) and mean WIS by phase')
    note = (f'{SAMPLE_NOTE} The pre-peak row of panel B repeats panel A for comparison. Mean WIS is on the count scale '
            f'(lower is better); the fixed-width column is the additive shift; \u0394WIS is the change relative to the original forecast computed from unrounded means; '
            f'90% width is the mean width of the 90% interval; log WIS is the mean WIS on the log(1 + count) scale. '
            f'Online scale update (single-level, ACI-like): causal per-horizon online scale update with step size '
            f'\u03b3 = 0.05 advanced along the real timeline without resetting across phases or seasons. The nominal '
            f'coverage is 0.95.')
    tables.append(Table(tid, 'tab_main',
                        'Empirical 95% interval coverage and mean WIS of the original ensemble forecasts and of the '
                        'corrections, subnational panel. Panel A: pre-peak turning points with all correction variants; '
                        'panel B: all four event phases for the main variants.',
                        [pA, pB], note, size='footnotesize', tabcolsep=3.2, generator=GEN,
                        data_sources=['results/rev_summary.json', 'results/rev2_decomp.csv', 'results/causal_aci.json',
                                      'results/causal_aci_tables.json']))
    # rev_summary.json also carries an 'aci' arm that is NOT the causal online scale update of the table
    text_issue(tid, 'online scale update, pre-peak', f"{CA['scalar_0.05']['turn_peak']['wis']:.1f} (causal_aci.json, used)",
               f"{S['turn_peak']['aci']['wis']:.1f} / cov {S['turn_peak']['aci']['cov95']:.3f} (rev_summary.json key aci)",
               'result files disagree: rev_summary.json[aci] is an earlier non-causal variant; the manuscript (and '
               'table4.json) use causal_aci.json scalar_0.05, which is what the table shows')


# ----------------------------------------------------------------------------------------------------------------
# tab:decomp
# ----------------------------------------------------------------------------------------------------------------
def build_decomp():
    tid = 'tab:decomp'
    lam = LAM[LAM.phase == 'turn_peak'].set_index('variant')
    body = []
    for lab, key in [('Median term', 'med'), ('Width', 'width'), ('Below lower bound', 'below'), ('Above upper bound', 'above')]:
        body.append([lab] + R(tid, lab, [('Original', lam.loc['orig', key], 3, 'f'), ('Log-location', lam.loc['logshift', key], 3, 'f')]))
    body.append(RULE)
    body.append(['Total log WIS'] + R(tid, 'Total log WIS', [('Original', lam.loc['orig', 'lwis'], 3, 'f'),
                                                          ('Log-location', lam.loc['logshift', 'lwis'], 3, 'f')]))
    pA = P_('lrr', ['Component', 'Original', 'Log-location'], body, title='A. Log-scale WIS components')
    body = []
    for lab, v in [('1.0 (log-location shift)', 'lam1.0'), ('1.4', 'lam1.4'), ('1.6', 'lam1.6')]:
        body.append([lab] + R(tid, lab, [('95% cov.', lam.loc[v, 'cov'], 3, 'f'), ('Log WIS', lam.loc[v, 'lwis'], 3, 'f')]))
    pB = P_('lrr', ['\u03bb', '95% cov.', 'Log WIS'], body, title='B. Fixed centre, log-width multiplier \u03bb')
    red = 100 * (lam.loc['lam1.0', 'lwis'] - lam.loc['lam1.4', 'lwis']) / lam.loc['lam1.0', 'lwis']
    note_check(tid, 'extra reduction of log WIS lambda 1.0 -> 1.4 (%)', red, 1, r'is (\d+\.\d+)\\%')
    # panel B has to be a separate stacked panel; rows are registered after panel A (same order as the old tabulars)
    note = (f'Pre-peak turning points, subnational panel, <i>n</i> = {S["turn_peak"]["n"]:,}. Log WIS is WIS computed on '
            f'log(1 + count); the four components in panel A sum to it up to rounding. Log-location shift leaves the '
            f'width term unchanged (relative log width). In panel B the centre stays at the log-location-shifted median '
            f'and the log half-widths are multiplied by \u03bb. The additional reduction of log WIS from \u03bb = 1 to '
            f'\u03bb = 1.4 is {red:.1f}%.')
    tables.append(Table(tid, 'tab_decomp',
                        'Decomposition of the pre-peak WIS on the log scale (panel A) and the effect of widening around '
                        'the shifted centre (panel B).',
                        [pA, pB], note, size='footnotesize', tabcolsep=4.0, generator=GEN,
                        data_sources=['results/rev2_lambda.csv', 'results/rev_summary.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:boot
# ----------------------------------------------------------------------------------------------------------------
def build_boot():
    tid = 'tab:boot'
    body, prev = [], None
    for r in T4['rows']:
        if prev is not None and r['phase'] != prev:
            body.append(RULE)
        name = ONLINE if r['correction'].startswith('Online scale') else r['correction']
        label = (r['phase'] if r['phase'] != prev else '', name)
        cells = R(tid, f"{r['phase']} / {name}",
                  [('\u0394WIS', r['d_wis'], 1, 's'), ('95% CI lo', r['d_wis_ci'][0], 1, 's'), ('95% CI hi', r['d_wis_ci'][1], 1, 's'),
                   ('\u0394coverage', r['d_cov'], 3, 's'), ('95% CI lo', r['d_cov_ci'][0], 3, 's'), ('95% CI hi', r['d_cov_ci'][1], 3, 's')])
        body.append([label[0], label[1], cells[0], f'[{cells[1]}, {cells[2]}]', cells[3], f'[{cells[4]}, {cells[5]}]'])
        prev = r['phase']
    p = P_('llrlrl', ['Phase', 'Correction', '\u0394WIS', '95% CI', '\u0394coverage', '95% CI'], body)
    note = (f'{SAMPLE_NOTE} Intervals are 95% cluster-bootstrap intervals (resampling season \u00d7 jurisdiction clusters, '
            f'<i>B</i> = {B_BOOT:,} resamples under one fixed seed, {T4["seed"]}). {BOOT_SENTENCE} Negative \u0394WIS is an '
            f'improvement; \u0394coverage is in absolute coverage (0.01 = 1 percentage point). The online scale update '
            f'(single-level, ACI-like) uses the causal per-horizon update (\u03b3 = 0.05).')
    tables.append(Table(tid, 'tab_boot',
                        'Paired differences from the original forecast (corrected minus original) in mean WIS and in 95% '
                        'coverage, by phase and correction, with cluster-bootstrap intervals.',
                        [p], note, size='footnotesize', tabcolsep=3.0, display='mean_ci', n_seeds=B_BOOT, generator=GEN,
                        data_sources=['results/table4.json']))
    text_issue(tid, 'bootstrap intervals', 'table4.json (B=10,000, seed 11; matches the old table)',
               'rev3_boot.json (older bootstrap run; intervals differ slightly, e.g. pre-peak additive '
               f"[{J('rev3_boot.json')['turn_peak_add_hist']['add_hist_diff'][0]:.1f}, {J('rev3_boot.json')['turn_peak_add_hist']['add_hist_diff'][1]:.1f}])",
               'two result files hold different intervals for the same contrasts; the table uses table4.json, which the '
               'old manuscript also reproduces; rev3_boot.json is not used')


# ----------------------------------------------------------------------------------------------------------------
# tab:frontier
# ----------------------------------------------------------------------------------------------------------------
def build_frontier():
    tid = 'tab:frontier'
    fr_pk = [tuple(x) for x in S['frontier']['turn_peak']]     # (lambda, WIS, coverage)
    fr_st = [tuple(x) for x in S['frontier']['stable']]
    pk, st = S['turn_peak'], S['stable']
    lam_pk = next(x for x in fr_pk if round(x[2], 3) >= 0.950)
    lam_st = next(x for x in fr_st if x[2] >= st['orig']['cov95'])
    one_pk = next(x for x in fr_pk if abs(x[0] - 1.0) < 1e-9)
    one_st = next(x for x in fr_st if abs(x[0] - 1.0) < 1e-9)
    on = CA['scalar_0.05']['turn_peak']

    def row(phase, name, lam, cov, wis):
        return [phase, name] + R(tid, f'{phase or "(cont.)"} / {name}',
                                 [('\u03bb', lam, 2, 'f') if lam is not None else ('\u03bb', None, 2, 'f'),
                                  ('95% coverage', cov, 3, 'f'), ('Mean WIS', wis, 1, 'f')])
    body = []
    rows = [('Pre-peak', 'Original', None, pk['orig']['cov95'], pk['orig']['wis']),
            ('', 'Fixed-width shift (additive)', None, pk['addshift']['cov95'], pk['addshift']['wis']),
            ('', f'{ONLINE}, \u03b3 = 0.05', None, on['cov'], on['wis']),
            ('', 'Widening curve: log-location shift', one_pk[0], one_pk[2], one_pk[1]),
            ('', 'Widening curve: log-location + widening', lam_pk[0], lam_pk[2], lam_pk[1]),
            None,
            ('Stable', 'Original', None, st['orig']['cov95'], st['orig']['wis']),
            ('', 'Widening curve: log-location shift', one_st[0], one_st[2], one_st[1]),
            ('', 'Widening curve: log-location + widening', lam_st[0], lam_st[2], lam_st[1])]
    for r in rows:
        if r is None:
            body.append(RULE)
            continue
        phase, name, lam, cov, wis = r
        cells = [phase, name]
        if lam is None:
            c = R(tid, f'{phase or "(cont.)"} / {name}', [('95% coverage', cov, 3, 'f'), ('Mean WIS', wis, 1, 'f')])
            # old table prints an em dash for lambda: that token is not numeric, so it is not registered
            cells += [DASH] + c
        else:
            cells += R(tid, f'{phase or "(cont.)"} / {name}', [('\u03bb', lam, 2, 'f'), ('95% coverage', cov, 3, 'f'), ('Mean WIS', wis, 1, 'f')])
        body.append(cells)
    lams = [x[0] for x in fr_pk]
    step = (lams[-1] - lams[0]) / (len(lams) - 1)
    p = P_('llrrr', ['Phase', 'Forecast', '\u03bb', '95% coverage', 'Mean WIS'], body)
    note = (f'{SAMPLE_NOTE} Widening-curve rows come from the {len(lams)}-point scan of the relative log-width multiplier \u03bb '
            f'({lams[0]:.1f} to {lams[-1]:.1f} in steps of {step:.2f}) around the log-location-shifted median, using the same '
            f'parameterisation as panel B of Table 3; \u03bb = 1.00 is the log-location shift itself, and '
            f'\u03bb = {lam_pk[0]:.2f} (pre-peak) and \u03bb = {lam_st[0]:.2f} (stable) are the smallest scanned multipliers '
            f'reaching coverage 0.950 (to three decimals) and the original stable-phase coverage of '
            f'{st["orig"]["cov95"]:.3f}, respectively.')
    note_check(tid, 'pre-peak lambda', lam_pk[0], 2, r'and \$\\lambda = (1\.\d+)\$ \(pre-peak\)')
    note_check(tid, 'stable lambda', lam_st[0], 2, r'\$\\lambda = (1\.\d+)\$ \(stable\)')
    note_check(tid, 'steps', step, 2, r'in steps of (0\.\d+)')
    tables.append(Table(tid, 'tab_frontier',
                        'Points on the coverage\u2013WIS curve of the log-location shift with relative log-width '
                        'multiplier \u03bb, against the unshifted original and the alternative corrections.',
                        [p], note, size='footnotesize', tabcolsep=4.0, generator=GEN,
                        data_sources=['results/rev_summary.json', 'results/causal_aci.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:lag
# ----------------------------------------------------------------------------------------------------------------
def build_lag():
    tid = 'tab:lag'
    body = []
    for a in SENS['A_window']:
        lab = a['variant']
        lab = {'Original': 'Original', '14-day': '14-day window', '28-day': '28-day window',
               '56-day (main)': '56-day window (main)', 'Horizon-specific bh': 'Horizon-specific <i>b<sub>h</sub></i> (56-day)'}[lab]
        body.append([lab] + R(tid, lab, [('Pre-peak coverage', a['peak_cov'], 3, 'f'), ('Pre-peak WIS', a['peak_wis'], 1, 'f'),
                                         ('Post-peak coverage', a['post_cov'], 3, 'f'), ('Post-peak WIS', a['post_wis'], 1, 'f')]))
    pA = P_('lrrrr', ['', C('Pre-peak', 2, 'c', True), C('Post-peak', 2, 'c', True)] if False else
               [['', C('Pre-peak', 2, 'c', True), C('Post-peak', 2, 'c', True)], ['Variant', 'Coverage', 'WIS', 'Coverage', 'WIS']],
               body, title='A. Calibration window and horizon-specific estimation')
    ns = ', '.join(str(h['n']) for h in SENS['B_horizon'])
    body = []
    for h in SENS['B_horizon']:
        k = int(h['horizon'])
        lab = '1 week' if k == 1 else f'{k} weeks'
        body.append([lab] + R(tid, lab, [('Raw cov.', h['raw_cov'], 3, 'f'), ('Above upper', h['above_upper'], 3, 'f'),
                                         ('Raw WIS', h['raw_wis'], 1, 'f'), ('Corr. cov.', h['corr_cov'], 3, 'f'),
                                         ('Corr. WIS', h['corr_wis'], 1, 'f'), ('Median b56', h['median_b56'], 3, 'f'),
                                         ('Median r', h['median_r'], 3, 'f')]))
    pB = P_('lrrrrrrr', ['Horizon', 'Raw cov.', 'Above upper', 'Raw WIS', 'Corr. cov.', 'Corr. WIS',
                            'Median <i>b</i><sub>56</sub>', 'Median <i>r</i>'], body,
               title=f'B. Pre-peak failure by horizon (<i>n</i> = {ns})')
    body = []
    for c in SENS['C_bias']:
        lab = f"{c['window'][1:]} days"
        body.append([lab] + R(tid, lab, [('Mean b', c['mean_b'], 3, 'f'), ('SD of b', c['sd'], 3, 'f'),
                                         ('RMSE vs. r', c['rmse'], 3, 'f'), ('Corr. with r', c['corr'], 3, 's')]))
    pC = P_('lrrrr', ['Window', 'Mean <i>b</i>', 'SD of <i>b</i>', 'RMSE vs. <i>r</i>', 'Corr. with <i>r</i>'], body,
               title='C. Bias estimates across windows, pre-peak')
    note = (f'{SAMPLE_NOTE} Panel A applies the log-location shift; coverage targets 0.95, WIS on the count scale, and '
            f'<i>b<sub>h</sub></i> is the bias estimated separately for each forecast horizon. Panel B: Raw = original '
            f'forecasts, Corr. = log-location shift with the 56-day window; Above upper = share of observations above the '
            f'upper 95% bound; <i>b</i><sub>56</sub> = estimated log bias, <i>r</i> = realised log error (medians). Panel C: '
            f'mean realised log error <i>r</i> is {SENS["peak_mean_r"]:.3f}; SD uses the <i>n</i> \u2212 1 denominator; RMSE and '
            f'Pearson correlation are against <i>r</i>.')
    note_check(tid, 'mean realised log error', SENS['peak_mean_r'], 3, r'is (0\.\d+);')
    tables.append(Table(tid, 'tab_lag',
                        'Lag ceiling of the location correction: calibration window and horizon-specific estimation (A), '
                        'horizon breakdown of the pre-peak failure (B), and bias estimates against the realised log error (C).',
                        [pA, pB, pC], note, size='footnotesize', tabcolsep=4.0, generator=GEN,
                        data_sources=['results/sensitivity.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:aci
# ----------------------------------------------------------------------------------------------------------------
def build_aci():
    tid = 'tab:aci'
    o = {p: S[p]['orig'] for p in ['turn_peak', 'post_peak', 'stable']}
    ls = {p: S[p]['logshift'] for p in ['turn_peak', 'post_peak', 'stable']}
    cols = [('Pre-peak', 'turn_peak'), ('Post-peak', 'post_peak'), ('Stable', 'stable')]

    def specs(getter):
        out = []
        for lab, ph in cols:
            c, w = getter(ph)
            out += [(f'{lab} cov.', c, 3, 'f'), (f'{lab} WIS', w, 1, 'f')]
        return out
    body = [['Original'] + R(tid, 'Original', specs(lambda ph: (o[ph]['cov95'], o[ph]['wis'])))]
    for g in ['0.05', '0.15', '0.3']:
        lab = f'\u03b3 = {float(g):.2f}'
        body.append([lab] + R(tid, lab, specs(lambda ph, g=g: (CA[f'scalar_{g}'][ph]['cov'], CA[f'scalar_{g}'][ph]['wis']))))
    body.append(['Log-location shift'] + R(tid, 'Log-location shift', specs(lambda ph: (ls[ph]['cov95'], ls[ph]['wis']))))
    pA = P_('lrrrrrr', [['', C('Pre-peak', 2, 'c', True), C('Post-peak', 2, 'c', True), C('Stable', 2, 'c', True)],
                           ['Variant'] + ['Cov.', 'WIS'] * 3], body,
               title='A. Single-level online scale update (ACI-like), step-size sweep')
    # panel B
    c0, cl = o['turn_peak']['cov95'], ls['turn_peak']['cov95']
    w0, wl = o['turn_peak']['wis'], ls['turn_peak']['wis']
    body = []
    gaps = {}
    for lab, key in [('Symmetric scale', 'scalar'), ('Per-quantile (<code>quant</code>)', 'quant'),
                     ('Additive log (<code>add_quant</code>)', 'add_quant')]:
        for g in ['0.15', '0.3']:
            d = CA[f'{key}_{g}']
            gap = (d['turn_peak']['cov'] - c0) / (cl - c0)
            gaps[(key, g)] = (gap, (w0 - d['turn_peak']['wis']) / (w0 - wl), d['post_peak']['wis'] / o['post_peak']['wis'] - 1)
            plain = lab.replace('<code>', '').replace('</code>', '')
            body.append([lab, f'{float(g):.2f}'] + R(
                tid, f'{plain} {float(g):.2f}',
                [('Pre-peak cov.', d['turn_peak']['cov'], 3, 'f'), ('Pre-peak WIS', d['turn_peak']['wis'], 1, 'f'),
                 ('Pre-peak log WIS', d['turn_peak']['lwis'], 3, 'f'), ('% cov. gap', gap, 1, 'p'),
                 ('Post-peak cov.', d['post_peak']['cov'], 3, 'f'), ('Post-peak WIS', d['post_peak']['wis'], 1, 'f'),
                 ('Stable cov.', d['stable']['cov'], 3, 'f'), ('Stable WIS', d['stable']['wis'], 1, 'f')]))
    hdr = [['', '', C('Pre-peak', 4, 'c', True), C('Post-peak', 2, 'c', True), C('Stable', 2, 'c', True)],
           ['Variant', '\u03b3', 'Cov.', 'WIS', 'Log WIS', '% cov. gap', 'Cov.', 'WIS', 'Cov.', 'WIS']]
    pB = P_('lrrrrrrrrr', hdr, body, title='B. Symmetric vs. asymmetric online variants (\u03b3 = 0.15 and 0.30)')
    q, a = gaps[('quant', '0.3')], gaps[('add_quant', '0.3')]
    note = (f'{SAMPLE_NOTE} Panel A: per-horizon symmetric scale updated on the real timeline (outcomes available 7 days '
            f'after their target week, no state reset at phase or season boundaries, target miscoverage 0.05, scale clipped to '
            f'[0.5, 3] with an <i>m</i> \u2264 0 guard); log-location shift repeated from Table 2. Panel B: % cov. '
            f'gap is (<i>C</i><sub>variant</sub> \u2212 <i>C</i><sub>orig</sub>)/(<i>C</i><sub>log-loc.</sub> \u2212 '
            f'<i>C</i><sub>orig</sub>), and all gap percentages and changes are computed from unrounded means. Per-quantile '
            f'(<code>quant</code>) keeps the median fixed; at \u03b3 = 0.30 it recovers {100 * q[0]:.1f}% of the coverage gap '
            f'and {100 * q[1]:.1f}% of the WIS gap with {sg(100 * q[2], 1)}% post-peak WIS. Unanchored additive log '
            f'(<code>add_quant</code>) updates all 23 quantiles (including the median) on the log scale with offsets clipped '
            f'to [\u22121.5, 1.5], closing {100 * a[0]:.1f}% of the coverage gap and {100 * a[1]:.1f}% of the WIS gap at '
            f'{sg(100 * a[2], 1)}% post-peak WIS.')
    note_check(tid, 'quant 0.30 coverage gap (%)', 100 * q[0], 1, r'recovers (\d+\.\d+)\\%')
    note_check(tid, 'quant 0.30 WIS gap (%)', 100 * q[1], 1, r'and (\d+\.\d+)\\% of the WIS gap with')
    note_check(tid, 'quant 0.30 post-peak WIS change (%)', 100 * q[2], 1, r'with \$\+(\d+\.\d+)\\%\$ post-peak')
    note_check(tid, 'add_quant 0.30 coverage gap (%)', 100 * a[0], 1, r'closing (\d+\.\d+)\\%')
    note_check(tid, 'add_quant 0.30 WIS gap (%)', 100 * a[1], 1, r'and (\d+\.\d+)\\% of the WIS gap at')
    note_check(tid, 'add_quant 0.30 post-peak WIS change (%)', 100 * a[2], 1, r'at \$\+(\d+\.\d+)\\%\$ post-peak')
    tables.append(Table(tid, 'tab_aci',
                        'Causal online adaptation on the real timeline: step-size sweep for the symmetric single-level '
                        'scale update (A) and side-by-side comparison of symmetric, median-anchored per-quantile, and '
                        'unanchored additive log-space pinball variants (B).',
                        [pA, pB], note, size='footnotesize', tabcolsep=3.0, generator=GEN,
                        data_sources=['results/rev_summary.json', 'results/causal_aci.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:growth
# ----------------------------------------------------------------------------------------------------------------
def build_growth():
    tid = 'tab:growth'
    labels = {'<-0.15': f'< {MINUS}0.15', '-0.15~-0.05': f'{MINUS}0.15 to {MINUS}0.05', '-0.05~0.05': f'{MINUS}0.05 to 0.05',
              '0.05~0.15': '0.05 to 0.15', '>0.15': '> 0.15'}
    body = []
    for r in G['table8_growth']:
        lab = labels[r['bin']]
        body.append([lab] + R(tid, lab, [('n', r['n'], 0, 'k'), ('95% coverage', r['cov95'], 3, 'f'),
                                         ('Above upper', r['above_upper'], 3, 'f'), ('WIS', r['wis'], 1, 'f')]))
    n_pk = sum(r['n'] for r in G['table8_growth'])
    assert n_pk == S['turn_peak']['n']
    trig = G['trigger_gt_015_by_phase']
    share_top = G['table8_growth'][-1]['n'] / n_pk
    p = P_('lrrrr', ['Causal growth <i>g</i><sub>0</sub>(<i>t</i>) at origin', '<i>n</i>', '95% coverage', 'Above upper', 'WIS'], body)
    note = (f'Pre-peak turning points, subnational panel, <i>n</i> = {n_pk:,}; <i>g</i><sub>0</sub>(<i>t</i>) = '
            f'log(1 + <i>y</i><sub><i>t</i>\u22127</sub>) \u2212 log(1 + <i>y</i><sub><i>t</i>\u221214</sub>) uses strictly completed '
            f'weeks preceding forecast origin <i>t</i>; cut points \u22120.15, \u22120.05, 0.05, 0.15. The &gt; 0.15 group holds '
            f'{100 * share_top:.1f}% of pre-peak forecasts, yet <i>g</i><sub>0</sub>(<i>t</i>) &gt; 0.15 also fires in '
            f'{100 * trig["post_peak"]:.1f}% of post-peak and {100 * trig["shoulder"]:.1f}% of shoulder forecasts.').replace('&gt;', '>')
    note_check(tid, 'share of pre-peak forecasts with g0 > 0.15 (%)', 100 * share_top, 1, r'group holds (\d+\.\d+)\\%')
    note_check(tid, 'post-peak trigger share (%)', 100 * trig['post_peak'], 1, r'fires in (\d+\.\d+)\\% of post-peak')
    note_check(tid, 'shoulder trigger share (%)', 100 * trig['shoulder'], 1, r'and (\d+\.\d+)\\% of shoulder')
    tables.append(Table(tid, 'tab_growth',
                        'Pre-peak coverage by strictly causal lag-1 log growth <i>g</i><sub>0</sub>(<i>t</i>) available at '
                        'forecast origin.',
                        [p], note, size='footnotesize', tabcolsep=4.0, generator=GEN,
                        data_sources=['results/gate.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:gate
# ----------------------------------------------------------------------------------------------------------------
def build_gate():
    tid = 'tab:gate'
    taus = ['0.05', '0.1', '0.15', '0.2', '0.3']
    hdr = ['\u03b8', 'Trigger rate', 'Recall', 'Precision', '\u0394 pre-peak', '\u0394 post-peak', '\u0394 shoulder', '\u0394 stable',
           'All-phase WIS', 'Mean \u0394']
    body = [Sub('A. Log-location arm')]
    c = R(tid, 'Original', [('All-phase WIS', G['orig_wis'], 1, 'f')])
    body.append(['Original', DASH, DASH, DASH, DASH, DASH, DASH, DASH, c[0], DASH])
    ud = G['unconditional_phase_delta']
    c = R(tid, 'Unconditional',
          [('Trigger rate', 1.0, 1, 'p'), ('\u0394 pre-peak', ud['turn_peak'], 1, 's'), ('\u0394 post-peak', ud['post_peak'], 1, 's'),
           ('\u0394 shoulder', ud['shoulder'], 1, 's'), ('\u0394 stable', ud['stable'], 1, 's'),
           ('All-phase WIS', G['unconditional_wis'], 1, 'f'), ('Mean \u0394', G['unconditional_wis'] - G['orig_wis'], 1, 's')])
    body.append(['Unconditional', c[0], DASH, DASH] + c[1:])
    for t in taus:
        d = G['phase_delta'][t]
        body.append([f'{float(t):.2f}'] + R(tid, f'theta {float(t):.2f}',
                    [('Trigger rate', d['trigger'], 1, 'p'), ('Recall', d['recall'], 1, 'p'), ('Precision', d['precision'], 1, 'p'),
                     ('\u0394 pre-peak', d['turn_peak'], 1, 's'), ('\u0394 post-peak', d['post_peak'], 1, 's'),
                     ('\u0394 shoulder', d['shoulder'], 1, 's'), ('\u0394 stable', d['stable'], 1, 's'),
                     ('All-phase WIS', d['overall'], 1, 'f'), ('Mean \u0394', d['mean_delta'], 1, 's')]))
    body.append(RULE)
    body.append(Sub('B. Multiplicative fixed-width arm (same causal gate)'))
    mul = GATE_CSV[GATE_CSV.arm == 'mul'].set_index('tau')
    for t in taus:
        r = mul.loc[float(t)]
        d = G['phase_delta'][t]
        assert abs(r.share_on - d['trigger']) < 1e-3 and abs(r.recall - d['recall']) < 1e-3
        body.append([f'{float(t):.2f}'] + R(tid, f'theta {float(t):.2f} (multiplicative)',
                    [('Trigger rate', r.share_on, 1, 'p'), ('Recall', r.recall, 1, 'p'), ('Precision', r.precision, 1, 'p'),
                     ('\u0394 pre-peak', r.turn, 1, 's'), ('\u0394 post-peak', r.post, 1, 's'), ('\u0394 shoulder', r.shoulder, 1, 's'),
                     ('\u0394 stable', r.stable, 1, 's'), ('All-phase WIS', r.overall, 1, 'f'), ('Mean \u0394', r.mean_delta, 1, 's')]))
    # Sub rows are placed so that panel A precedes B; RULE between arms as in the old table
    p = P_('lrrrrrrrrr', [hdr], body)
    lo = G['phase_delta']['0.3']['mean_delta'] / G['orig_wis']
    hi = (G['unconditional_wis'] - G['orig_wis']) / G['orig_wis']
    t_u = ud['turn_trough']
    t_20 = G['phase_delta']['0.2']['turn_trough']
    note = (f'Pooled over the three complete seasons, subnational panel, all phases (<i>n</i> = {G["n"]:,}; shoulder included). '
            f'Trigger rate = share of forecasts for which <i>g</i><sub>0</sub>(<i>t</i>) &gt; \u03b8; recall and precision refer '
            f'to pre-peak turning points. \u0394 columns: change in mean WIS relative to original forecasts by phase (negative = '
            f'improvement); mean \u0394 = change in all-phase mean WIS relative to original {G["orig_wis"]:.1f}, computed from '
            f'unrounded means ({sg(100 * lo, 1)}% to {sg(100 * hi, 1)}% on the log-location arm). Trough \u0394WIS (not shown as a '
            f'column; <i>n</i> = {N["turn_trough"]}) is {sg(t_u, 1)} unconditional and {sg(t_20, 1)} at \u03b8 = 0.20 on the '
            f'log-location arm.').replace('&gt;', '>')
    note_check(tid, 'mean delta, theta 0.30 (%)', 100 * lo, 1, r'\(\$\+(\d+\.\d+)\\%\$ to')
    note_check(tid, 'mean delta, unconditional (%)', 100 * hi, 1, r'to \$\+(\d+\.\d+)\\%\$ on')
    note_check(tid, 'trough delta unconditional', t_u, 1, r'is \$\+(\d+\.\d+)\$ unconditional')
    note_check(tid, 'trough delta theta 0.20', t_20, 1, r'and \$\+(\d+\.\d+)\$ at')
    tables.append(Table(tid, 'tab_gate',
                        f'Strictly causal lag-1 growth gate across thresholds \u03b8: correction is applied only when '
                        f'<i>g</i><sub>0</sub>(<i>t</i>) > \u03b8, pooled over three complete seasons (<i>n</i> = {G["n"]:,}), subnational panel.',
                        [p], note, size='footnotesize', tabcolsep=3.0, generator=GEN,
                        data_sources=['results/gate.json', 'results/rev2_gate.csv']))


# ----------------------------------------------------------------------------------------------------------------
# tab:loso
# ----------------------------------------------------------------------------------------------------------------
def build_loso():
    tid = 'tab:loso'
    body = []
    for s in SEASONS:
        b, lo = G['by_season'][s], G['loso'][s]
        lab = season_label(s)
        body.append([lab] + R(tid, lab, [('Original WIS', b['orig'], 1, 'f'), ('Gated WIS', b['gated'], 1, 'f'), ('\u0394', b['delta'], 1, 's'),
                                         ('Trigger rate', b['trigger'], 1, 'p'), ('Held-out \u0394 (LOSO)', lo['delta'], 1, 's'),
                                         ('\u03b8*', lo['tau_star'], 2, 'f')]))
    body.append(RULE)
    thr = G['phase_delta']['0.2']
    c = R(tid, 'Pooled', [('Original WIS', G['orig_wis'], 1, 'f'), ('Gated WIS', thr['overall'], 1, 'f'),
                          ('\u0394', thr['mean_delta'], 1, 's'), ('Trigger rate', thr['trigger'], 1, 'p')])
    body.append(['Pooled'] + c + [DASH, DASH])
    lo_ci = G['pooled_delta_ci']
    best = G['in_season_best']['2025']
    p = P_('lrrrrrr', ['Season', 'Orig. WIS', 'Gated WIS', '\u0394', 'Trigger rate', 'Held-out \u0394 (LOSO)', 'Selected \u03b8*'], body)
    grid = G['taus']
    note = (f'Mean WIS over all phases, subnational panel (shoulder included); gated WIS at \u03b8 = 0.20. \u0394 = gated minus '
            f'original mean WIS computed from unrounded means; the pooled 95% cluster-bootstrap interval is '
            f'{ci_str(lo_ci[0], lo_ci[1], 1)} (season \u00d7 jurisdiction, <i>B</i> = {B_BOOT:,} resamples). {BOOT_SHORT} '
            f'LOSO: the threshold \u03b8* in the grid {grid[0]:.2f} to {grid[-1]:.2f} minimising training WIS on the other two seasons '
            f'is applied to the held-out season. The best threshold within 2025\u201326 alone is \u03b8 = {best["tau_in"]:.2f} '
            f'(\u0394 = {sg(best["delta"], 1)}), still yielding a net loss.')
    note_check(tid, 'pooled CI lower', lo_ci[0], 1, r'interval is \$\[\+(\d+\.\d+),')
    note_check(tid, 'pooled CI upper', lo_ci[1], 1, r'\[\+\d+\.\d+, \+(\d+\.\d+)\]')
    note_check(tid, 'in-season best theta 2025', best['tau_in'], 2, r'\$\\theta = (0\.\d+)\$ \(\$\\Delta')
    note_check(tid, 'in-season best delta 2025', best['delta'], 1, r'\(\$\\Delta = \+(\d+\.\d+)\$\)')
    trg = [100 * G['loso'][s]['trigger'] for s in SEASONS]
    note_check(tid, 'LOSO trigger rate, lowest (%) [prose]', min(trg), 1, r'down to (\d+\.\d+)\\%--', whole=True, kind='text-check')
    note_check(tid, 'LOSO trigger rate, highest (%) [prose]', max(trg), 1, r'--(\d+\.\d+)\\%, yet', whole=True, kind='text-check')
    for key, pat in [('hard_1wk', r'hard.{0,6}1wk\} yields mean LOSO \$\\Delta = \+(\d+\.\d+)\$'),
                     ('smooth_2wk', r'smooth.{0,6}2wk\} yields \$\+(\d+\.\d+)\$'),
                     ('non_decel', r'non.{0,6}decel\} yields \$\+(\d+\.\d+)\$'),
                     ('soft_linear', r'soft.{0,6}linear\} yields \$\+(\d+\.\d+)\$')]:
        note_check(tid, f'mean LOSO delta, gate architecture {key} [prose]', G['ablations'][key]['loso_mean_delta'], 1, pat,
                   whole=True, kind='text-check')
    tables.append(Table(tid, 'tab_loso',
                        'Per-season effect of the strictly causal lag-1 growth gate at \u03b8 = 0.20 and leave-one-season-out '
                        '(LOSO) transfer of the threshold.',
                        [p], note, size='footnotesize', tabcolsep=3.4, display='mean_ci', n_seeds=B_BOOT, generator=GEN,
                        data_sources=['results/gate.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:sdecomp
# ----------------------------------------------------------------------------------------------------------------
def build_sdecomp():
    tid = 'tab:sdecomp'
    body = []
    for s in SEASONS:
        d = G['table11_sdecomp'][s]
        lab = season_label(s)
        body.append([lab] + R(tid, lab, [(c, d[k], 2, 's') for c, k in [('Pre-peak', 'turn_peak'), ('Post-peak', 'post_peak'),
                                                                        ('Shoulder', 'shoulder'), ('Trough', 'turn_trough'),
                                                                        ('Stable', 'stable'), ('Total', 'total')]] +
                              [('AUC of g0', d['auc_g0'], 3, 'f')]))
    p = P_('lrrrrrrr', ['Season', 'Pre-peak', 'Post-peak', 'Shoulder', 'Trough', 'Stable', 'Total', 'AUC of <i>g</i><sub>0</sub>'], body)
    note = ('Each entry is the phase-specific change in mean WIS multiplied by the phase\u2019s share of the season\u2019s forecasts, '
            'so that the five phase columns to the right of the season label add to the season total up to rounding (positive = '
            'gated WIS higher than original). Totals correspond to the per-season changes of the per-season gate table. AUC of '
            '<i>g</i><sub>0</sub>: separation of pre-peak turning points from the stable phase by strictly causal lag-1 growth '
            '<i>g</i><sub>0</sub>(<i>t</i>). Gate at \u03b8 = 0.20. Subnational panel.')
    for s in SEASONS:
        d = G['table11_sdecomp'][s]
        assert abs(sum(d[k] for k in ['turn_peak', 'post_peak', 'shoulder', 'turn_trough', 'stable']) - d['total']) < 1e-6
    pk7 = [G['post_peak_0_7d_delta'][s] for s in SEASONS]
    for s, v, pat in zip(SEASONS, pk7, [r'inflates WIS by (\d+\.\d+) in', r'\}, (\d+\.\d+) in \\mbox\{2024',
                                        r'and (\d+\.\d+) in \\mbox\{2025--26\}\. This post-peak']):
        note_check(tid, f'WIS inflation on forecasts issued 0-7 days after a peak, {season_label(s)} [prose]', v, 1, pat,
                   whole=True, kind='text-check')
    for s, pat in zip(SEASONS, [r'\((0\.\d+), 0\.\d+ and 0\.\d+ across', r'\(0\.\d+, (0\.\d+) and 0\.\d+ across',
                                r'\(0\.\d+, 0\.\d+ and (0\.\d+) across']):
        note_check(tid, f'ROC-AUC of g0, {season_label(s)} [prose]', G['table11_sdecomp'][s]['auc_g0'], 3, pat, whole=True,
                   kind='text-check')
    tables.append(Table(tid, 'tab_sdecomp',
                        'Season-by-phase decomposition of the strictly causal lag-1 growth gate at \u03b8 = 0.20 (contribution '
                        'to the change in season mean WIS).',
                        [p], note, size='footnotesize', tabcolsep=4.0, generator=GEN, data_sources=['results/gate.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:sens   (old panels B and C only, relabelled A and B)
# ----------------------------------------------------------------------------------------------------------------
def old_prose_rows(tid, tabular_index):
    """Raw text rows of a single-column prose tabular of the old table."""
    bodies = re.findall(r'\\begin\{tabular\}[^\n]*\n(.*?)\\end\{tabular\}', old_block(tid), re.S)
    body = bodies[tabular_index]
    after = body.split('\\midrule', 1)[1].split('\\bottomrule', 1)[0]
    return [x.strip() for x in re.split(r'\\\\\s*\n', after.strip() + '\n') if x.strip()]


def build_sens():
    tid = 'tab:sens'
    body = []
    for d in SENS['D_season']:
        lab = season_label(d['season'])
        body.append([lab] + R(tid, lab, [('Pre-peak n', d['peak_n'], 0, 'k'), ('WIS orig.', d['peak_wis_orig'], 1, 'f'),
                                         ('WIS fixed-width', d['peak_wis_fixed'], 1, 'f'), ('WIS log-loc.', d['peak_wis_logshift'], 1, 'f'),
                                         ('Cov. orig.', d['peak_cov_orig'], 3, 'f'), ('Cov. log-loc.', d['peak_cov_logshift'], 3, 'f'),
                                         ('Post-peak n', d['post_n'], 0, 'k'), ('Post-peak WIS orig.', d['post_wis_orig'], 1, 'f'),
                                         ('Post-peak WIS log-loc.', d['post_wis_logshift'], 1, 'f')]))
    hdr = [['', C('Pre-peak', 5, 'c', True), C('Post-peak', 3, 'c', True)],
           ['Season', '<i>n</i>', 'WIS orig.', 'WIS fixed', 'WIS log-loc.', 'Cov. orig.', 'Cov. log-loc.', '<i>n</i>', 'WIS orig.', 'WIS log-loc.']]
    hdr[0] = ['', C('Pre-peak', 6, 'c', True), C('Post-peak', 3, 'c', True)]
    pA = P_('lrrrrrrrrr', hdr, body, title='A. Per season, ensemble forecasts (subnational)')

    usn = LED['us_national']
    pre, post = US['turn_peak'], US['post_peak']
    assert usn['turn_peak']['orig_cov'] == pre['cov'] and usn['post_peak']['orig_wis'] == post['wis']
    alt = EVS['alt_events']
    # Items follow the reading order of the prose of the old panel C, so that the audit can pair the tokens.
    us_items = [('US n', US['n'], 0, 'k'), ('pre-peak n', pre['n'], 0, 'k'),
                ('pre-peak cov. orig.', pre['cov'], 3, 'f'), ('pre-peak cov. log-loc.', pre['cov_shift'], 3, 'f'),
                ('pre-peak WIS orig.', pre['wis'], 0, 'k'), ('pre-peak WIS log-loc.', pre['wis_shift'], 0, 'k'),
                ('pre-peak cov. orig. (ED rule run)', usn['turn_peak']['orig_cov'], 3, 'f'),
                ('pre-peak cov. ED-accel + upper', usn['turn_peak']['ed_cov'], 3, 'f'),
                ('pre-peak WIS orig. (ED rule run)', usn['turn_peak']['orig_wis'], 0, 'k'),
                ('pre-peak WIS ED-accel + upper', usn['turn_peak']['ed_wis'], 0, 'k'),
                ('post-peak n', post['n'], 0, 'k'),
                ('post-peak WIS orig.', post['wis'], 0, 'k'), ('post-peak WIS log-loc.', post['wis_shift'], 0, 'k'),
                ('post-peak WIS orig. (ED rule run)', usn['post_peak']['orig_wis'], 0, 'k'),
                ('post-peak WIS ED-accel + upper', usn['post_peak']['ed_wis'], 0, 'k'),
                ('post-peak cov. orig.', usn['post_peak']['orig_cov'], 3, 'f'),
                ('post-peak cov. ED-accel + upper', usn['post_peak']['ed_cov'], 3, 'f'),
                ('all-phase WIS orig.', usn['orig_all_wis'], 0, 'k'), ('all-phase WIS ED-accel + upper', usn['ed_all_wis'], 0, 'k'),
                ('all-phase delta', usn['all_delta'], 1, 's'), ('trigger rate (%)', 100 * usn['trigger_rate'], 1, 'pp')]
    alt_items = [('prominence (%)', 100 * alt['prominence'], 0, 'pp'), ('min. spacing (weeks)', alt['distance'], 0, 'f'),
                 ('pre-peak cov. orig.', alt['peak_cov_orig'], 3, 'f'), ('pre-peak cov. log-loc.', alt['peak_cov_shift'], 3, 'f'),
                 ('pre-peak WIS orig.', alt['peak_wis_orig'], 1, 'f'), ('pre-peak WIS log-loc.', alt['peak_wis_shift'], 1, 'f'),
                 ('stable WIS orig.', alt['stable_wis_orig'], 1, 'f'), ('stable WIS log-loc.', alt['stable_wis_shift'], 1, 'f')]
    p_us, p_alt = old_prose_rows(tid, 2)
    REG[tid].append({'label': 'US national series', 'items': us_items, 'old': True, 'old_tokens': tokens(p_us)})
    REG[tid].append({'label': 'Alternative event definition', 'items': alt_items, 'old': True, 'old_tokens': tokens(p_alt)})
    hdr = [['', '', C('Original', 2, 'c', True), C('Log-location', 2, 'c', True), C('ED rule', 2, 'c', True)],
           ['Setting / phase', '<i>n</i>', 'Cov.', 'WIS', 'Cov.', 'WIS', 'Cov.', 'WIS']]
    body = [Sub(f'US national series (all phases, <i>n</i> = {US["n"]})'),
            ['Pre-peak', th(pre['n']), f(pre['cov'], 3), th(pre['wis']), f(pre['cov_shift'], 3), th(pre['wis_shift']),
             f(usn['turn_peak']['ed_cov'], 3), th(usn['turn_peak']['ed_wis'])],
            ['Post-peak', th(post['n']), f(post['cov'], 3), th(post['wis']), f(post['cov_shift'], 3), th(post['wis_shift']),
             f(usn['post_peak']['ed_cov'], 3), th(usn['post_peak']['ed_wis'])],
            ['All phases', th(US['n']), f(US['pooled']['cov'], 3), th(US['pooled']['wis']), DASH, DASH, DASH, th(usn['ed_all_wis'])],
            Sub(f'Alternative event definition, subnational ({100 * alt["prominence"]:.0f}% prominence, {alt["distance"]}-week minimum spacing)'),
            ['Pre-peak', th(alt['peak_n']), f(alt['peak_cov_orig'], 3), f(alt['peak_wis_orig'], 1), f(alt['peak_cov_shift'], 3),
             f(alt['peak_wis_shift'], 1), DASH, DASH],
            ['Stable', DASH, DASH, f(alt['stable_wis_orig'], 1), DASH, f(alt['stable_wis_shift'], 1), DASH, DASH]]
    pB = P_('lrrrrrrr', hdr, body, title='B. US national series and alternative event definition')
    note = (f'Panel A compares original forecasts against the fixed-width (additive) and log-location shifts for the hub ensemble '
            f'(subnational; log-location columns repeat the by-season values of the main analysis). Panel B: WIS of the US national '
            f'series is on the national count scale, hence much larger than subnational WIS; ED rule is the '
            f'focal ED-accel + upper-tail rule applied to the US national series, whose all-phase WIS changes from '
            f'{th(usn["orig_all_wis"])} to {th(usn["ed_all_wis"])} (\u0394 = {sg(usn["all_delta"], 1)}, trigger rate '
            f'{pc(usn["trigger_rate"], 1)}). The US national series is excluded from the subnational panel. The alternative event '
            f'definition uses a {100 * alt["prominence"]:.0f}% prominence threshold and a {alt["distance"]}-week minimum separation '
            f'on the subnational panel (main: 20%, 4 weeks); original and log-location values are for the hub ensemble. Forecasts '
            f'from the incomplete 2026\u201327 season (including its {EVS["season_2026_partial"]["peak_n"]} pre-peak ensemble rows) '
            f'are excluded from all tables. A dash marks a quantity that is not stored in the result files.')
    text_issue(tid, 'old panel A (cross-model, dropped from this table)', '52 of 71 models improved by log-location; median -14.2%',
               'data_manifest.md section 4.2 (loader bug, corrected): 51 of 71; median -10.6%; fixed-width median -15.4% (saved -14.6%)',
               'old manuscript differs (outside this table): the saved per-model results were produced with a loader bug; panel A is '
               'not reproduced here')
    note_check(tid, '2026-27 pre-peak ensemble rows excluded', EVS['season_2026_partial']['peak_n'], 0, r'its (\d+) pre-peak')
    tables.append(Table(tid, 'tab_sens',
                        'Sensitivity of the location-correction results across seasons (A), for the US national series, and '
                        'under an alternative event definition (B).',
                        [pA, pB], note, size='footnotesize', tabcolsep=3.6, generator=GEN,
                        data_sources=['results/sensitivity.json', 'results/us_series.json', 'results/leading_ed.json',
                                      'results/event_sensitivity.json']))


# ----------------------------------------------------------------------------------------------------------------
# tab:robust
# ----------------------------------------------------------------------------------------------------------------
def build_robust():
    tid = 'tab:robust'
    R_ = LED['robustness']
    v24, v25, l14 = R_['vintages_2426'], R_['vintages_2526_simultaneous'], R_['lag14_double_delay']
    v25_rb = J('data_prep/leading_ed_rebuilt.json')['robustness']['vintages_2526_simultaneous']
    vs = VS
    f24, r24 = vs['realtime_vintages_2426']['final_2426'], vs['realtime_vintages_2426']['vintage_2426']
    arm = LED['arms']['ed_accel_upper']

    def line(label, orig, pre, gate_w, gate_d, ed_w, ed_d, ed_ci, trig):
        c = R(tid, label, [('Orig. WIS', orig, 1, 'f'), ('Pre-peak log-loc. WIS', pre, 1, 'f'), ('Hosp. gate WIS', gate_w, 1, 'f'),
                           ('Hosp. gate delta', gate_d, 1, 's'), ('ED-accel + upper WIS', ed_w, 1, 'f'), ('ED-accel + upper delta', ed_d, 2, 's'),
                           ('ED-accel + upper CI lo', ed_ci[0], 2, 's'), ('ED-accel + upper CI hi', ed_ci[1], 2, 's'),
                           ('ED trig.', trig, 1, 'p')])
        return [label, c[0], c[1], f'{c[2]} ({c[3]})', f'{c[4]} ({c[5]} [{c[6]}, {c[7]}])', c[8]]
    body = [
        line('Final truth, 2024\u201326 (lag 7)', f24['orig_all_wis'], f24['turn_peak']['shift_wis'], f24['gate_0.20_wis'],
             f24['gate_0.20_delta'], v24['final_wis'], v24['final_delta'], v24['final_ci'], v24['final_trigger']),
        line('Real-time hosp., 2024\u201326 (55 snap.)', r24['orig_all_wis'], r24['turn_peak']['shift_wis'], r24['gate_0.20_wis'],
             r24['gate_0.20_delta'], v24['rt_hosp_wis'], v24['rt_hosp_delta'], v24['rt_hosp_ci'], v24['rt_hosp_trigger']),
        RULE,
        line('Final truth, 2025\u201326 (lag 7)', f24['season_2025']['orig_wis'], v25['final_prepeak_logshift_wis'],
             f24['season_2025']['gate_0.20_wis'], f24['season_2025']['gate_0.20_delta'], v25['final_wis'], v25['final_delta'],
             v25['final_ci'], v25['final_trigger']),
        line('Real-time hosp. + ED, 2025\u201326 (28 snap.)', r24['season_2025']['orig_wis'], v25_rb['rt_hosp_prepeak_logshift_wis'],
             r24['season_2025']['gate_0.20_wis'], r24['season_2025']['gate_0.20_delta'], v25_rb['rt_both_wis'], v25_rb['rt_both_delta'],
             v25_rb['rt_both_ci'], v25_rb['rt_both_trigger']),
        RULE,
        line('Final truth, 2023\u201326 (lag 7)', vs['final_lag7']['orig_all_wis'], vs['final_lag7']['turn_peak']['shift_wis'],
             vs['final_lag7']['gate_0.20_wis'], vs['final_lag7']['gate_0.20_delta'], arm['all_wis'], arm['all_delta'],
             arm['all_delta_ci'], arm['trigger_rate']),
        line('14-day double lag, 2023\u201326 (lag 14)', vs['final_lag14']['orig_all_wis'], vs['final_lag14']['turn_peak']['shift_wis'],
             vs['final_lag14']['gate_0.20_wis'], vs['final_lag14']['gate_0.20_delta'], l14['all_wis'], l14['all_delta'],
             l14['all_delta_ci'], l14['trigger_rate']),
    ]
    # per-season rows (new): 14-day double lag and, for comparison, final truth; values from leading_ed.json
    prose = re.search(r'under two-week double delay \((.*?)\)\.', OLD, re.S).group(1)
    prose_tok = [t for t in tokens(prose) if '.' in t[2]]          # drop the season labels, keep deltas and interval limits
    assert len(prose_tok) == 9, prose_tok
    body.append(RULE)
    body.append(Sub('ED-accel + upper-tail by season, 14-day double lag'))
    for i, s in enumerate(SEASONS):
        d = l14['seasons'][s]
        lab = f'{season_label(s)} (<i>n</i> = {d["n"]:,})'
        c = R(tid, f'14-day double lag, {season_label(s)}',
              [('Orig. WIS', d['orig_wis'], 1, 'f'), ('ED-accel + upper WIS', d['wis'], 1, 'f'), ('delta', d['delta_wis'], 2, 's'),
               ('CI lo', d['delta_ci'][0], 2, 's'), ('CI hi', d['delta_ci'][1], 2, 's')])
        REG[tid][-1]['old_tokens'] = [None, None] + prose_tok[3 * i:3 * i + 3]
        body.append([lab, c[0], DASH, DASH, f'{c[1]} ({c[2]} [{c[3]}, {c[4]}])', DASH])
    body.append(Sub('ED-accel + upper-tail by season, final truth (lag 7)'))
    for s in SEASONS:
        d = arm['seasons'][s]
        lab = f'{season_label(s)} (<i>n</i> = {d["n"]:,})'
        c = R(tid, f'final truth, {season_label(s)}',
              [('Orig. WIS', d['orig_wis'], 1, 'f'), ('ED-accel + upper WIS', d['wis'], 1, 'f'), ('delta', d['delta_wis'], 2, 's'),
               ('CI lo', d['delta_ci'][0], 2, 's'), ('CI hi', d['delta_ci'][1], 2, 's')], old=False)
        body.append([lab, c[0], DASH, DASH, f'{c[1]} ({c[2]} [{c[3]}, {c[4]}])', DASH])
    hdrA = [['', '', 'Pre-peak', 'Hosp. gate', 'ED-accel + upper-tail', 'ED'],
            ['Truth / visibility regime', 'Orig. WIS', 'log-loc. WIS', 'WIS (\u0394)', 'WIS (\u0394 [95% CI])', 'trig.']]
    pA = P_('lrrrrr', hdrA, body,
               title=f'A. Real-time truth vintages and 14-day reporting delay (<i>n</i> = {v24["n"]:,}; {v25["n"]:,}; {G["n"]:,})')

    arms = LED['arms']
    sf = RX['scale_free_robustness']['arms']
    rows_b = []
    for lab, src, kind in [('Original', 'orig', 'sf'), ('Fixed-width, additive', 'fixed_add', 'sf'), ('Log-location shift', 'logshift', 'sf'),
                           ('Online scale update (symmetric, \u03b3 = 0.30)', 'aci_scalar_0.3', 'sf'),
                           ('Online per-quantile (<code>quant</code>, \u03b3 = 0.30)', 'aci_quant_0.3', 'sf'),
                           ('Unanchored <code>add_quant</code> (\u03b3 = 0.30)', 'aci_add_quant_0.3', 'sf'),
                           ('Hosp-accel + upper-tail', 'hosp_accel_upper', 'led'),
                           ('ED-accel + sym.', 'ed_accel_sym', 'led'),
                           ('ED-pos + upper-tail', 'ed_pos_upper', 'led'),
                           ('ED-accel + upper-tail', 'ed_accel_upper', 'led')]:
        if kind == 'sf':
            a = sf[src]
            vals = [a['turn_peak']['per100k_wis'], a['turn_peak']['lwis'], a['post_peak']['per100k_wis'], a['post_peak']['lwis'],
                    a['all']['per100k_wis'], a['all']['lwis']]
        else:
            a = arms[src]
            vals = [a['phases']['turn_peak']['per100k_wis'], a['phases']['turn_peak']['log_wis'], a['phases']['post_peak']['per100k_wis'],
                    a['phases']['post_peak']['log_wis'], a['per100k_wis'], a['log_wis']]
        rows_b.append((lab, vals))
    mins = [min(r[1][j] for r in rows_b) for j in range(6)]
    body = []
    cols = ['Pre-peak per-100k', 'Pre-peak log WIS', 'Post-peak per-100k', 'Post-peak log WIS', 'All per-100k', 'All log WIS']
    dec = [2, 3, 2, 3, 2, 3]
    for lab, vals in rows_b:
        plain = re.sub(r'</?code>', '', lab)
        cells = R(tid, plain, [(cols[j], vals[j], dec[j], 'f') for j in range(6)])
        cells = [f'<b>{c}</b>' if vals[j] == mins[j] else c for j, c in enumerate(cells)]
        body.append([lab] + cells)
    hdrB = [['', C('Pre-peak', 2, 'c', True), C('Post-peak', 2, 'c', True), C('All phases', 2, 'c', True)],
            ['Treatment'] + ['Per-100k', 'Log WIS'] * 3]
    pB = P_('lrrrrrr', hdrB, body,
               title='B. Scale-free scoring: WIS per 100,000 population and log WIS across correction arms (2023\u201326)')

    # statements of the note, all read from result files
    avail = v25['rt_ed_t1_available_share']
    rb = {e['path']: e for e in REGEN['files']['leading_ed.json']['top_diffs']}
    rb_share = rb['/robustness/vintages_2526_simultaneous/rt_ed_t1_available_share']['new']
    rb_trig = rb['/robustness/vintages_2526_simultaneous/rt_both_trigger']['new']
    d0, d1 = sorted(ED_MANIFEST)[0], sorted(ED_MANIFEST)[-1]
    n_loc = RX['scale_free_robustness']['n_locs']
    glm = RX['scale_free_robustness']['gate_loso_by_metric']
    best_all = [min(r[1][4] for r in rows_b), min(r[1][5] for r in rows_b)]
    sym_row = next(r for r in rows_b if 'ED-accel + sym' in r[0])
    focal_row = rows_b[-1]
    note = (f'Panel A: {vs["vintage_snapshots_used"]} archived FluSight hospital snapshots (2024\u201326, selected on or before '
            f'reference date \u2212 3 days, paired with final ED proxy) and {v25["ed_snapshots_used"]} archived ED snapshots (2025\u201326, '
            f'{d0} to {d1}, simultaneous ED + hospital visibility) test real-time revisions; the 14-day double delay shifts both '
            f'hospital residual/growth cutoffs and ED growth signals back by 7 days over 2023\u201326. All \u0394 and intervals are computed '
            f'from unrounded means (<i>B</i> = {B_BOOT:,}). All intervals in this table use the season \u00d7 jurisdiction scheme and understate uncertainty; '
            f'dependence-robust week-cluster intervals for final-truth pooled and per-season changes are reported in Tables 13 and 14. The per-season rows give the paired differences of '
            f'ED-accel + upper-tail from the original forecast under the 14-day double lag and, for comparison, on final '
            f'truth; dashes mark quantities that are not stored per season. Panel A uses the {vs["vintage_snapshots_used"]} hospital and {v25_rb["ed_snapshots_used"]} ED '
            f'snapshots rebuilt from the hub git history (rule: last commit on the first-parent history dated at least '
            f'3 days before the reference date; rebuilt ED snapshots give {100 * rb_share:.1f}% real-time ED availability and a '
            f'{100 * rb_trig:.1f}% trigger rate in 2025\u201326); an archived snapshot set with {100 * avail:.1f}% ED availability ({100 * v25["rt_both_trigger"]:.1f}% trigger rate) gives the same paired WIS change (\u22121.49). '
            f'Panel B: CDC population-normalised WIS (per 100k residents) and log(1 + count) WIS across all {n_loc} subnational '
            f'jurisdictions (pre-peak <i>n</i> = {N["turn_peak"]:,}, post-peak <i>n</i> = {N["post_peak"]:,}, all phases <i>n</i> = '
            f'{N_ALL:,}); bold marks the lowest unrounded value in each column (ED-pos + upper-tail is 1.0408 vs. 1.0422 for ED-accel + upper-tail on all-phase per-100k WIS). '
            f'The all-phase paired difference of '
            f'ED-accel + upper-tail from the original is {sg(arm["per100k_delta"], 3)} '
            f'{ci_str(arm["per100k_ci"][0], arm["per100k_ci"][1], 3)} per 100k ({sg(l14["per100k_delta"], 3)} '
            f'{ci_str(l14["per100k_ci"][0], l14["per100k_ci"][1], 3)} under the 14-day lag) and {sg(arm["log_delta"], 4)} '
            f'{ci_str(arm["log_ci"][0], arm["log_ci"][1], 4)} on log WIS ({sg(l14["log_delta"], 4)} '
            f'{ci_str(l14["log_ci"][0], l14["log_ci"][1], 4)} under the 14-day lag). ED-accel + sym. has the lower '
            f'all-phase log WIS ({f(sym_row[1][5], 3)} vs. {f(focal_row[1][5], 3)}), at a higher post-peak log WIS '
            f'({f(sym_row[1][3], 3)} vs. {f(focal_row[1][3], 3)}). Leave-one-season-out changes of the lag-1 hospital gate '
            f'(2023\u201324, 2024\u201325, 2025\u201326): ' + ', '.join(sg(glm['per100k_wis'][s]['delta'], 3) for s in SEASONS) +
            ' per 100k; ' + ', '.join(sg(glm['log_wis'][s]['delta'], 3) for s in SEASONS) + ' log WIS.')
    note_check(tid, 'ED availability (%), saved snapshots', 100 * avail, 1, r'\$(75\.5)\\%\$', whole=True)
    note_check(tid, 'gate LOSO per100k 2023-24', glm['per100k_wis']['2023']['delta'], 3, r'gate LOSO changes remain adverse or inconsistent \(\$\+(\d+\.\d+)\$')
    note_check(tid, 'ED-accel + upper per100k delta', arm['per100k_delta'], 3, r'improvements \$(-0\.\d+)\$')
    note_check(tid, 'ED-accel + upper log WIS delta', arm['log_delta'], 4, r'and \$(-0\.0071)\$')
    note_check(tid, 'pre-peak log-location coverage, real-time hospital vintages [prose]', r24['turn_peak']['shift_cov'], 3,
               r'pre-peak log-location coverage \(\$(0\.\d+)\$ vs\.\\ \$0\.\d+\$\)', whole=True, kind='text-check')
    note_check(tid, 'pre-peak log-location coverage, final truth 2024-26 [prose]', f24['turn_peak']['shift_cov'], 3,
               r'pre-peak log-location coverage \(\$0\.\d+\$ vs\.\\ \$(0\.\d+)\$\)', whole=True, kind='text-check')
    text_issue(tid, '"on 6 of the 28 forecast origins ... (75.5% real-time t-7 availability)"', '6 of 28 origins; 75.5%',
               f'saved results: availability {100 * avail:.1f}% of rows (leading_ed.json vintages_2526_simultaneous.rt_ed_t1_available_share); '
               f'rebuilt snapshots {100 * rb_share:.1f}% (data_prep/results_regeneration_compare.json)',
               'not in results: no result file stores the number of stale origins ("6 of 28"); the count is left out of the table note')
    text_issue(tid, 'rebuilt-snapshot trigger rate', '9.14% (data_manifest.md section 4.3)',
               f'{100 * rb_trig:.4f}% (results_regeneration_compare.json rt_both_trigger new = {rb_trig:.6f})',
               'old manuscript differs: the manifest text says 9.14% but the stored value rounds to 9.13%; the table note uses the stored value')
    text_issue(tid, 'bold on focal rule', 'bold on ED-accel + upper-tail all-phase 1.04 and 0.317 (focal rule as optimum)',
               f'column minima: all-phase per-100k {f(best_all[0], 4)} (ED-pos + upper-tail) vs focal {f(focal_row[1][4], 4)}; '
               f'all-phase log WIS {f(best_all[1], 4)} (ED-accel + sym.) vs focal {f(focal_row[1][5], 4)}',
               'old manuscript differs: the focal rule is not the numerical optimum in either column; bold now marks column minima')
    tables.append(Table(tid, 'tab_robust',
                        'Robustness to real-time surveillance vintages and reporting delays (A), and scale-free scoring metrics (B), '
                        'subnational panel, hub ensemble.',
                        [pA, pB], note, size='footnotesize', tabcolsep=2.6, display='mean_ci', n_seeds=B_BOOT, generator=GEN,
                        data_sources=['results/vintage_sensitivity.json', 'results/leading_ed.json', 'results/robustness_extra.json',
                                      'results/data_prep/results_regeneration_compare.json', 'results/data_prep/vintages_ed_manifest.json']))


# ----------------------------------------------------------------------------------------------------------------
def write_audit():
    spec = [('tab:phases', 2, None), ('tab:main', 1, None), ('tab:decomp', 1, None), ('tab:boot', 2, None),
            ('tab:frontier', 2, None), ('tab:lag', 1, None), ('tab:aci', [1, 2], None), ('tab:growth', 1, None),
            ('tab:gate', 1, None), ('tab:loso', 1, None), ('tab:sdecomp', 1, None), ('tab:sens', 1, [1]),
            ('tab:robust', 1, None)]
    for tid, nl, tabs in spec:
        compare(tid, nl, tabs)
    rows = AUDIT_ROWS + EXTRA_AUDIT
    for r in rows:
        if r['match'] is False and not r['note']:
            r['note'] = 'UNREVIEWED'
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ['table_id', 'row_label', 'col_label', 'old_value', 'new_value', 'match', 'note']
    with AUDIT_CSV.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in cols})
    df = pd.DataFrame(rows)
    print('\naudit summary (cell-level, table cells + note statistics; new rows not counted):')
    for tid, g in df[df.row_label != 'text'].groupby('table_id', sort=False):
        g = g[g.match.isin([True, False])]
        print(f'  {tid:12s} match {int((g.match == True).sum()):4d}  mismatch {int((g.match == False).sum()):3d}')
    cell = df[(df.row_label != 'text') & df.match.isin([True, False])]
    print(f'  total: match {int((cell.match == True).sum())}, mismatch {int((cell.match == False).sum())}')
    print(f'  text / result-file disagreements listed separately (row_label == text): {int((df.row_label == "text").sum())}')
    print(f'  written {len(df)} audit rows to {AUDIT_CSV}')


def main():
    run = Path(sys.argv[1]).resolve()
    build_phases(); build_main(); build_decomp(); build_boot(); build_frontier(); build_lag(); build_aci(); build_growth()
    build_gate(); build_loso(); build_sdecomp(); build_sens(); build_robust()
    write_tables(tables, run / 'tables', run / 'tables_html')
    print(f'wrote {len(tables)} tables to {run / "tables"}')
    write_audit()


if __name__ == '__main__':
    main()
