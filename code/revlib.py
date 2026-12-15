"""Shared library for the five revision experiments (exp1 ... exp5).

Everything here is deterministic: one master seed, B = 5000 bootstrap draws, 2 threads.

Contents
  * data access to the all-model scoring table (build_scoring_table.py) and ED series;
  * row-level WIS / log-WIS / coverage scoring (identical to the authors' pipeline, checked in exp1);
  * generic correction arms (gate x ramp x sign-condition), the authors' Table-12 arms;
  * dependence-robust inference: season x reference-week cluster bootstrap, moving-block bootstrap over
    weeks (block length 2/4/8), the authors' legacy season x jurisdiction cluster bootstrap;
    all use common random numbers (the same draws for every arm), so contrasts between arms are paired.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '2'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
os.environ.setdefault('FLUSIGHT_STUDY', str(REPO.parent / 'study'))
sys.path.insert(0, str(CODE))

from hub_io import LEV, QC  # noqa: E402
from paths import P  # noqa: E402

RES = REPO / 'results' / 'revision'
FIG = REPO / 'figures' / 'revision'
RES.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 20261214
B_DRAWS = 5000
SEASONS = (2023, 2024, 2025)
SEASON_LABEL = {2023: '2023-24', 2024: '2024-25', 2025: '2025-26', 2026: '2026-27'}
PHASES = ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']
HUB = Path(P('hub'))

# ---------------------------------------------------------------------------------------------- ramps
RAMPS = {
    'lin2t1': np.clip(2 * LEV - 1, 0, 1),                     # focal: w = max(0, 2 tau - 1)
    'full': np.ones(len(LEV)),                                # symmetric shift of all 23 quantiles
    'step50': (LEV > 0.5).astype(float),                      # whole upper half shifted by b
    'quad': np.clip(2 * LEV - 1, 0, 1) ** 2,                  # convex ramp
    'sqrt': np.sqrt(np.clip(2 * LEV - 1, 0, 1)),              # concave ramp
    'tail90': (LEV >= 0.9).astype(float),                     # only the extreme upper tail
}
W_UP = RAMPS['lin2t1']
W_FULL = RAMPS['full']


# ---------------------------------------------------------------------------------------------- scoring
def _wis_core(Q, y):
    """WIS from an (n,23) monotone quantile matrix; K = 11 central intervals + median, denominator K + 1/2."""
    lo = LEV[:11]
    l = Q[:, :11]
    u = Q[:, ::-1][:, :11]
    pen = np.maximum(l - y[:, None], 0).sum(1) + np.maximum(y[:, None] - u, 0).sum(1)
    return (0.5 * np.abs(y - Q[:, 11]) + (lo[None, :] * (u - l)).sum(1) + pen) / 11.5


def score_rows(Q, y):
    """Row-level scores: dict(wis, lwis, cov, above, below) with the authors' clipping/monotone convention."""
    Q = np.maximum.accumulate(np.clip(np.asarray(Q, float), 0, 1e6), axis=1)
    y = np.asarray(y, float)
    wis = _wis_core(Q, y)
    lwis = _wis_core(np.log1p(Q), np.log1p(y))
    lo975 = Q[:, 21]
    lo025 = Q[:, 1]
    return {'wis': wis, 'lwis': lwis, 'cov': ((lo025 <= y) & (y <= lo975)).astype(float),
            'above': (y > lo975).astype(float), 'below': (y < lo025).astype(float)}


# ---------------------------------------------------------------------------------------------- data
def scoring_table_path():
    return P('out/scoring_table.parquet')


def load_scoring(models=None, seasons=SEASONS, us=False, columns=None):
    """All-model scoring table (703,008 rows) restricted to models/seasons; main panel excludes 'US'."""
    filters = []
    t = pd.read_parquet(scoring_table_path(), columns=columns)
    if models is not None:
        t = t[t.model.isin(list(models))]
    if seasons is not None:
        t = t[t.season.isin(list(seasons))]
    if not us:
        t = t[t.location != 'US']
    t['model'] = t['model'].astype(str)
    for c in ('event_type', 'phase', 'ph4'):
        if c in t:
            t[c] = t[c].astype(str)
    return t


def pop_map():
    loc = pd.read_csv(HUB / 'auxiliary-data' / 'locations.csv', dtype={'location': str})
    loc['location'] = loc['location'].str.zfill(2)
    return dict(zip(loc['location'], loc['population'].astype(float)))


def prep_panel(t):
    """Sort deterministically and add population and cluster keys."""
    t = t.sort_values(['model', 'location', 'reference_date', 'horizon']).reset_index(drop=True)
    pm = pop_map()
    t['pop100k'] = t['location'].map(pm).to_numpy(float) / 1e5
    t['ref_key'] = t['reference_date'].dt.strftime('%Y-%m-%d')
    return t


def ensemble_panel(model='FluSight-ensemble'):
    return prep_panel(load_scoring([model]))


def ed_series():
    p = HUB / 'target-data' / 'target-ed-visits-prop.csv'
    ed = pd.read_csv(p, parse_dates=['date'], dtype={'location': str})
    ed['location'] = ed['location'].str.zfill(2)
    return ed.drop_duplicates(['date', 'location']).sort_values(['location', 'date']).reset_index(drop=True)


def hosp_series():
    p = HUB / 'target-data' / 'target-hospital-admissions.csv'
    h = pd.read_csv(p, parse_dates=['date'], dtype={'location': str})
    return h[['date', 'location', 'value']].drop_duplicates(['date', 'location']).sort_values(['location', 'date']).reset_index(drop=True)


def ed_growth(eps):
    """Lagged ED log-growth (g0 = l(t-7)-l(t-14), g1 = l(t-14)-l(t-21) at origin t), floor eps on the 0-1 proportion."""
    ed = ed_series()
    ed['l'] = np.log(np.clip(ed['value'], 0, None) + eps)
    ed['gr'] = ed.groupby('location')['l'].diff()
    ed['ged0'] = ed.groupby('location')['gr'].shift(1)
    ed['ged1'] = ed.groupby('location')['gr'].shift(2)
    return ed[['date', 'location', 'ged0', 'ged1']].rename(columns={'date': 'reference_date'})


# ---------------------------------------------------------------------------------------------- arms
def gate(df, kind, ged0=None, ged1=None):
    g0 = df['g0'].to_numpy(float)
    g1 = df['g1'].to_numpy(float)
    e0 = df['ged0'].to_numpy(float) if ged0 is None else ged0
    e1 = df['ged1'].to_numpy(float) if ged1 is None else ged1
    n = len(df)
    ed_acc = np.isfinite(e0) & np.isfinite(e1) & (e0 > 0) & (e0 >= e1)
    ho_acc = np.isfinite(g0) & np.isfinite(g1) & (g0 > 0) & (g0 >= g1)
    if kind == 'none':
        return np.ones(n, bool)
    if kind == 'ed_accel':
        return ed_acc
    if kind == 'ed_pos':
        return np.isfinite(e0) & (e0 > 0)
    if kind == 'hosp_accel':
        return ho_acc
    if kind == 'hosp_pos':
        return np.isfinite(g0) & (g0 > 0)
    if kind == 'hosp_thr020':
        return np.isfinite(g0) & (g0 > 0.20)
    if kind == 'ed_and_hosp_pos':
        return ed_acc & np.isfinite(g0) & (g0 > 0)
    if kind == 'ed_or_hosp_accel':
        return ed_acc | ho_acc
    raise ValueError(kind)


def log_shift(Q, b, w):
    return np.expm1(np.log1p(Q) + b[:, None] * w[None, :])


def apply_spec(df, Q0, gate_kind='ed_accel', ramp='lin2t1', bpos=True, bcol='b56', ged0=None, ged1=None):
    """Correction: on = gate & (b > 0 if bpos); shifted quantiles = log1p(q) + w(tau) * b where on, else original."""
    b = df[bcol].to_numpy(float)
    on = gate(df, gate_kind, ged0, ged1)
    if bpos:
        on = on & (b > 0)
    Qt = np.where(on[:, None], log_shift(Q0, b, RAMPS[ramp]), Q0)
    return Qt, on


# The authors' Table-12 arms (leading_ed.py) as generic specs
TABLE12 = {
    'uncond_sym': dict(gate_kind='none', ramp='full', bpos=False),
    'uncond_upper': dict(gate_kind='none', ramp='lin2t1', bpos=True),
    'hosp_gate_sym_020': dict(gate_kind='hosp_thr020', ramp='full', bpos=False),
    'hosp_accel_upper': dict(gate_kind='hosp_accel', ramp='lin2t1', bpos=True),
    'ed_accel_sym': dict(gate_kind='ed_accel', ramp='full', bpos=True),
    'ed_pos_upper': dict(gate_kind='ed_pos', ramp='lin2t1', bpos=True),
    'ed_accel_upper': dict(gate_kind='ed_accel', ramp='lin2t1', bpos=True),
}
ARM_LABEL = {
    'original': 'Original', 'uncond_sym': 'Uncond. sym.', 'uncond_upper': 'Uncond. upper (b56>0)',
    'hosp_gate_sym_020': 'Hosp gate (theta=0.20)', 'hosp_accel_upper': 'Hosp-accel + upper',
    'ed_accel_sym': 'ED-accel + sym.', 'ed_pos_upper': 'ED-pos + upper', 'ed_accel_upper': 'ED-accel + upper (focal)',
    'ed_loso_upper': 'ED-LOSO + upper',
}


# ---------------------------------------------------------------------------------------------- inference
class Boot:
    """Cluster / block bootstrap draws for a fixed panel.

    Week clusters are (season, reference_date); `season` is the season of the row's target week, as in the authors'
    pipeline, so a reference date near 1 August can fall into two clusters (that is the finest unit that keeps all
    jurisdictions of one origin and one season together).
    Schemes
      week       : resample weeks with replacement within each season, all jurisdictions kept together (primary)
      week_flat  : resample all season x week clusters in one pool (the reviewer's check)
      mbb2/4/8   : moving-block bootstrap over consecutive weeks within each season (overlapping blocks of length b,
                   ceil(n/b) blocks drawn, truncated to n weeks)
      locseason  : the authors' legacy season x jurisdiction clusters (one pool)
    Every statistic is a ratio of weighted cluster sums, so subsets (season, phase, state) reuse the same weights.
    """

    def __init__(self, df, B=B_DRAWS, seed=SEED):
        self.B = B
        self.seed = seed
        wk = df['season'].astype(int).astype(str) + '|' + df['ref_key']
        keys = sorted(set(wk))
        self.wk_keys = keys
        self.wk_season = np.array([int(k.split('|')[0]) for k in keys])
        self.wk_cid = pd.Categorical(wk, categories=keys).codes.astype(np.int64)
        ls = df['season'].astype(int).astype(str) + '|' + df['location'].astype(str)
        lk = sorted(set(ls))
        self.ls_keys = lk
        self.ls_cid = pd.Categorical(ls, categories=lk).codes.astype(np.int64)
        self.cache = {}
        self.season = df['season'].to_numpy()
        self.n = len(df)

    @staticmethod
    def _counts(idx, ncl):
        B = idx.shape[0]
        flat = (idx + np.arange(B)[:, None] * ncl).ravel()
        return np.bincount(flat, minlength=B * ncl).reshape(B, ncl).astype(np.float64)

    def scheme(self, name):
        """Return (cluster id per row, weight matrix B x n_clusters)."""
        if name in self.cache:
            return self.cache[name]
        offs = {'week': 1, 'week_flat': 2, 'mbb2': 3, 'mbb4': 4, 'mbb8': 5, 'locseason': 6}
        rng = np.random.default_rng(self.seed + offs[name])
        B = self.B
        if name == 'locseason':
            ncl = len(self.ls_keys)
            W = self._counts(rng.integers(0, ncl, size=(B, ncl)), ncl)
            out = (self.ls_cid, W)
        elif name == 'week_flat':
            ncl = len(self.wk_keys)
            W = self._counts(rng.integers(0, ncl, size=(B, ncl)), ncl)
            out = (self.wk_cid, W)
        else:
            ncl = len(self.wk_keys)
            W = np.zeros((B, ncl))
            for s in sorted(set(self.wk_season)):
                cols = np.flatnonzero(self.wk_season == s)
                n = len(cols)
                if name == 'week':
                    idx = rng.integers(0, n, size=(B, n))
                else:
                    b = int(name[3:])
                    k = int(np.ceil(n / b))
                    starts = rng.integers(0, n - b + 1, size=(B, k))
                    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(B, -1)[:, :n]
                W[:, cols] = self._counts(idx, n)
            out = (self.wk_cid, W)
        self.cache[name] = out
        return out

    # ---- statistics
    def ratio(self, name, num, den=None, mask=None):
        """Percentile CI of sum(num)/sum(den) (den=None -> mean of num) over the rows in `mask`."""
        cid, W = self.scheme(name)
        ncl = W.shape[1]
        if mask is None:
            c, nn = cid, num
            dd = None if den is None else den
        else:
            c, nn = cid[mask], num[mask]
            dd = None if den is None else den[mask]
        S = np.bincount(c, weights=nn, minlength=ncl)
        C = np.bincount(c, minlength=ncl).astype(float) if dd is None else np.bincount(c, weights=dd, minlength=ncl)
        point = S.sum() / C.sum() if C.sum() != 0 else np.nan
        with np.errstate(divide='ignore', invalid='ignore'):
            d = (W @ S) / (W @ C)
        d = d[np.isfinite(d)]
        return {'est': float(point), 'lo': float(np.quantile(d, .025)), 'hi': float(np.quantile(d, .975)),
                'se': float(d.std(ddof=1)), 'p_ge0': float((d >= 0).mean()), 'n_draws': int(len(d))}

    def draws_ratio(self, name, num, den=None, mask=None):
        cid, W = self.scheme(name)
        ncl = W.shape[1]
        c, nn = (cid, num) if mask is None else (cid[mask], num[mask])
        dd = None if den is None else (den if mask is None else den[mask])
        S = np.bincount(c, weights=nn, minlength=ncl)
        C = np.bincount(c, minlength=ncl).astype(float) if dd is None else np.bincount(c, weights=dd, minlength=ncl)
        with np.errstate(divide='ignore', invalid='ignore'):
            return (W @ S) / (W @ C)

    def cell_matrix(self, name, vals, cells, ncell, mask=None):
        """Cluster x cell sums of `vals` (cells = integer code per row)."""
        cid, W = self.scheme(name)
        ncl = W.shape[1]
        c = cid if mask is None else cid[mask]
        v = vals if mask is None else vals[mask]
        ce = cells if mask is None else cells[mask]
        return np.bincount(c * ncell + ce, weights=v, minlength=ncl * ncell).reshape(ncl, ncell)

    def legacy(self, diff, mask=None, B=None, seed=1):
        """The authors' season x jurisdiction cluster bootstrap (as scoring_core.boot_ci) on a row subset."""
        m = np.ones(self.n, bool) if mask is None else mask
        d = diff[m]
        cl = self.ls_cid[m]
        uc, inv = np.unique(cl, return_inverse=True)
        s = np.bincount(inv, weights=d)
        c = np.bincount(inv)
        idx = np.random.default_rng(seed).integers(0, len(uc), size=(B or self.B, len(uc)))
        v = s[idx].sum(1) / c[idx].sum(1)
        return {'est': float(d.mean()), 'lo': float(np.quantile(v, .025)), 'hi': float(np.quantile(v, .975))}


def cell_skill_stats(boot, scheme, w_new, w_old, cells, ncell, mask=None):
    """Per-cell skill = 1 - mean WIS_new / mean WIS_old (cell = jurisdiction x season); summary over cells with CI.

    Returns dict with median skill, mean skill, share of cells improved (skill > 0) and the number of cells; the
    interval reuses the weights of `scheme` (weeks resampled jointly for every cell)."""
    cid, W = boot.scheme(scheme)
    Sn = boot.cell_matrix(scheme, w_new, cells, ncell, mask)
    So = boot.cell_matrix(scheme, w_old, cells, ncell, mask)
    Cn = boot.cell_matrix(scheme, np.ones_like(w_new), cells, ncell, mask)
    ok = Cn.sum(0) > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        pt = 1 - Sn.sum(0)[ok] / So.sum(0)[ok]
        D = 1 - (W @ Sn[:, ok]) / (W @ So[:, ok])
    stats = {
        'median': (float(np.nanmedian(pt)), np.nanmedian(D, axis=1)),
        'mean': (float(np.nanmean(pt)), np.nanmean(D, axis=1)),
        'share_improved': (float(np.nanmean(pt > 0)), np.nanmean(D > 0, axis=1)),
    }
    out = {'n_cells': int(ok.sum())}
    for k, (p, d) in stats.items():
        d = d[np.isfinite(d)]
        out[k] = p
        out[k + '_lo'] = float(np.quantile(d, .025))
        out[k + '_hi'] = float(np.quantile(d, .975))
    return out


def fmt_ci(r, nd=2):
    return f"{r['est']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"


def save_json(obj, name):
    p = RES / name
    with open(p, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('saved', p, flush=True)
    return p


def run_meta():
    return {'seed': SEED, 'B': B_DRAWS, 'threads': 2,
            'numpy': np.__version__, 'pandas': pd.__version__,
            'hub_commit': Path(REPO / 'results' / 'hub_commit.txt').read_text().strip()
            if (REPO / 'results' / 'hub_commit.txt').exists() else None}


# ---------------------------------------------------------------------------------------------- shared stat collector
def collect_stats(boot, name, r, base, pop, scopes, schemes, legacy=True, extra=None):
    """Rows (arm x scope x metric x scheme) comparing row scores `r` with `base` (both dicts from score_rows).
    Metrics: d_wis, d_wis_per100k, d_logwis, d_cov95 (mean differences) and rel_* (percent change of the mean)."""
    dw = r['wis'] - base['wis']
    mets = {'d_wis': (dw, None), 'd_wis_per100k': (dw / pop, None), 'd_logwis': (r['lwis'] - base['lwis'], None),
            'd_cov95': (r['cov'] - base['cov'], None), 'rel_wis': (r['wis'], base['wis']),
            'rel_wis_per100k': (r['wis'] / pop, base['wis'] / pop), 'rel_logwis': (r['lwis'], base['lwis'])}
    out = []
    for sc_name, msk in scopes.items():
        for met, (num, den) in mets.items():
            for sch in schemes:
                if den is None:
                    res = boot.ratio(sch, num, mask=msk)
                else:
                    d = boot.draws_ratio(sch, num, den, mask=msk) - 1
                    res = {'est': 100 * float(num[msk].sum() / den[msk].sum() - 1), 'lo': 100 * float(np.quantile(d, .025)),
                           'hi': 100 * float(np.quantile(d, .975)), 'se': 100 * float(d.std(ddof=1)), 'p_ge0': float((d >= 0).mean()),
                           'n_draws': int(len(d))}
                out.append(dict(arm=name, scope=sc_name, n=int(msk.sum()), metric=met, scheme=sch, **(extra or {}), **res))
        if legacy:
            res = boot.legacy(dw, msk)
            out.append(dict(arm=name, scope=sc_name, n=int(msk.sum()), metric='d_wis', scheme='legacy', **(extra or {}), **res,
                            se=np.nan, p_ge0=np.nan, n_draws=B_DRAWS))
    return out


def std_scopes(df, phases=PHASES):
    sc = {'all': np.ones(len(df), bool)}
    for s in SEASONS:
        sc[SEASON_LABEL[s]] = (df['season'].to_numpy() == s)
    for p in phases:
        sc['phase:' + p] = (df['ph4'].to_numpy() == p)
    return sc
