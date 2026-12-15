"""Resolve every \\nm{key} used in the manuscript sources from the saved result files.

    python3 code/make_manuscript_numbers.py <RUN>          # RUN = paper project (sections/*.tex, main.tex)

Writes RUN/numbers.json (raw values, used by the reading-view builder) and RUN/numbers.tex (\\csname definitions).
Fails (exit 1) when a key cannot be resolved.  No number is typed by hand: every value is read from
REPO/results/** and formatted here.

Key grammar (arguments separated by '|'; spaces written as '+'):
  c|<csv>|<filter,filter,...>|<column spec>|<fmt>      csv under results/revision, results/ or results/data_prep
        filter  col=value  (exact)  |  col=@text (substring)  |  row=N (positional)
        column spec  <col>   |   ci:<est>:<lo>:<hi>   |   iv:<lo>:<hi>
  j|<json>|<path/with/slashes>|<fmt>                    json under results/revision, results/ or results/data_prep
        path segments index dicts by key and lists by integer
  x|<name>                                               named derived quantity defined in DERIVED below
Formats (<fmt>): f<d> fixed, s<d> signed fixed, p<d> percent of a fraction, ps<d> signed percent of a fraction,
  q<d> percent value already in percent units (signed), qq<d> same unsigned, n0 integer with thousands separator,
  i integer, pp<d> signed percentage points of a fraction, t text.
Intervals are rendered "[lo, hi]"; ci renders "est [lo, hi]".  True minus sign U+2212 is used.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES_DIRS = [REPO / 'results' / 'revision', REPO / 'results', REPO / 'results' / 'data_prep']
MINUS = '\u2212'

_cache: dict = {}


def _find(name: str, exts) -> Path:
    for d in RES_DIRS:
        for e in exts:
            p = d / f'{name}{e}'
            if p.exists():
                return p
    raise FileNotFoundError(name)


def csv(name: str) -> pd.DataFrame:
    if ('csv', name) not in _cache:
        _cache[('csv', name)] = pd.read_csv(_find(name, ['.csv']))
    return _cache[('csv', name)]


def js(name: str):
    if ('js', name) not in _cache:
        _cache[('js', name)] = json.loads(_find(name, ['.json']).read_text(encoding='utf-8'))
    return _cache[('js', name)]


def fmt(x, f: str) -> str:
    if f == 't':
        return str(x)
    if x is None or (isinstance(x, float) and np.isnan(x)):
        raise ValueError('NaN value')
    m = re.fullmatch(r'(ap|ps|pp|p|qq|q|s|f|n|i|a)(\d*)', f)
    if not m:
        raise ValueError(f'bad format {f}')
    kind, d = m.group(1), int(m.group(2) or 0)
    x = float(x)
    if kind == 'f':
        s = f'{x:.{d}f}'
    elif kind == 's':
        s = f'{x:+.{d}f}'
    elif kind == 'p':
        s = f'{100 * x:.{d}f}%'
    elif kind == 'a':
        s = f'{abs(x):.{d}f}'
    elif kind == 'ap':
        s = f'{abs(x):.{d}f}%'
    elif kind == 'ps':
        s = f'{100 * x:+.{d}f}%'
    elif kind == 'pp':
        s = f'{100 * x:+.{d}f}'
    elif kind == 'q':
        s = f'{x:+.{d}f}%'
    elif kind == 'qq':
        s = f'{x:.{d}f}%'
    elif kind == 'n':
        s = f'{x:,.0f}'
    else:
        s = f'{int(round(x))}'
    if re.fullmatch(r'[+-]?0(\.0*)?%?', s):       # rounded zero carries no sign
        s = s.lstrip('+-')
    return s.replace('-', MINUS)


def _filter(df: pd.DataFrame, spec: str) -> pd.Series:
    sub = df
    toks = []
    for tkn in spec.split(','):
        if tkn and ('=' in tkn or not toks):
            toks.append(tkn)
        elif tkn:
            toks[-1] += ',' + tkn
    for part in toks:
        if part.startswith('row='):
            return sub.iloc[int(part[4:])]
        col, _, val = part.partition('=')
        strs = sub[col].astype(str)
        if val.startswith('@'):
            hit = strs.str.contains(val[1:], regex=False)
            if not hit.any():
                hit = strs.str.contains(val[1:].replace('+', ' '), regex=False)
        else:
            hit = strs == val
            if not hit.any():
                hit = strs == val.replace('+', ' ')
        sub = sub[hit]
    if len(sub) != 1:
        raise ValueError(f'filter {spec!r} matched {len(sub)} rows')
    return sub.iloc[0]


def _resolve_c(parts):
    _, name, filt, col, f = parts
    row = _filter(csv(name), filt)
    if col.startswith('ci:'):
        _, e, lo, hi = col.split(':')
        return f'{fmt(row[e], f)} [{fmt(row[lo], f)}, {fmt(row[hi], f)}]'
    if col.startswith('iv:'):
        _, lo, hi = col.split(':')
        return f'[{fmt(row[lo], f)}, {fmt(row[hi], f)}]'
    v = row[col]
    return fmt(v, f)


def _resolve_j(parts):
    _, name, path, f = parts
    cur = js(name)
    for seg in [s for s in path.split('/') if s]:
        cur = cur[int(seg)] if isinstance(cur, list) else cur[seg]
    if isinstance(cur, list) and f.startswith('iv'):
        return f'[{fmt(cur[0], f[2:])}, {fmt(cur[1], f[2:])}]'
    return fmt(cur, f)


# -------------------------------------------------------------------- derived quantities
def _x_ratio_abs(a, b, f):
    return fmt(a / b, f)


DERIVED: dict = {}


def derived(name):
    def deco(fn):
        DERIVED[name] = fn
        return fn
    return deco


def resolve(key: str) -> str:
    parts = key.split('|')
    if parts[0] == 'c':
        return _resolve_c(parts)
    if parts[0] == 'j':
        return _resolve_j(parts)
    if parts[0] == 'x':
        return DERIVED[parts[1]]()
    raise ValueError(f'unknown key kind {parts[0]}')


# -------------------------------------------------------------------- collection
NM = re.compile(r'\\nm\{([^{}]+)\}')
SHORT = [  # shorthand macros of the template sources -> generic keys
    (re.compile(r'\\Eci\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}'), r'\\nm{c|exp1_arm_stats|arm=\1,scope=\2,metric=d_wis,scheme=\3|ci:est:lo:hi|s2}'),
    (re.compile(r'\\Ept\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}'), r'\\nm{c|exp1_arm_stats|arm=\1,scope=\2,metric=d_wis,scheme=\3|est|s2}'),
    (re.compile(r'\\Eiv\{([^{}]+)\}\{([^{}]+)\}\{([^{}]+)\}'), r'\\nm{c|exp1_arm_stats|arm=\1,scope=\2,metric=d_wis,scheme=\3|iv:lo:hi|s2}'),
]


def tex_escape(s: str) -> str:
    return (s.replace('\\', r'\textbackslash{}').replace('%', r'\%').replace('&', r'\&')
             .replace('#', r'\#').replace('_', r'\_').replace('\u2212', '$-$'))


def expand(text: str, values: dict, missing: list, name: str) -> str:
    for pat, rep in SHORT:
        text = pat.sub(rep, text)

    def sub(m):
        k = m.group(1)
        if k not in values:
            try:
                values[k] = resolve(k)
            except Exception as e:  # noqa: BLE001
                missing.append(f'{k}  [{name}]  -> {type(e).__name__}: {e}')
                return m.group(0)
        return tex_escape(values[k])
    return NM.sub(sub, text)


def main(run: Path) -> int:
    import derived_numbers  # noqa: F401  (registers DERIVED entries; lives next to this file)
    src_dir, out_dir = run / 'sections_src', run / 'sections'
    out_dir.mkdir(exist_ok=True)
    values, errors = {}, []
    for p in sorted(src_dir.glob('*.tex')):
        out = expand(p.read_text(encoding='utf-8'), values, errors, p.name)
        (out_dir / p.name).write_text(out, encoding='utf-8')
    (run / 'numbers.json').write_text(json.dumps(values, indent=0, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    print(f'{len(values)} numbers resolved, {len(errors)} errors')
    for e in errors:
        print('ERROR', e)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_manuscript_numbers as _m   # single module instance, so that derived_numbers registers into _m.DERIVED
    sys.exit(_m.main(Path(sys.argv[1])))
