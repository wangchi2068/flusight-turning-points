"""Compare regenerated outputs (FLUSIGHT_STUDY/out) with the saved summaries in results/.

    python3 code/compare_results.py RESULTS_DIR OUT_DIR REPORT_JSON [--rtol 1e-6]

Walks every JSON/CSV present in both directories, compares all numeric leaves and writes the files
with their number of compared values, number of differences (relative tolerance --rtol) and the
largest differences. Informational: it never changes any file, and exits 0 unless a file is missing
from OUT_DIR (i.e. an analysis was not regenerated).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd


def leaves(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f'{path}[{i}]')
    elif isinstance(x, bool):
        yield path, float(x)
    elif isinstance(x, (int, float)):
        yield path, float(x)
    elif x is None:
        yield path, math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_dir')
    ap.add_argument('out_dir')
    ap.add_argument('report_json')
    ap.add_argument('--rtol', type=float, default=1e-6)
    a = ap.parse_args()
    rep, missing = {}, []
    for f in sorted(Path(a.results_dir).iterdir()):
        if f.suffix not in ('.json', '.csv'):
            continue
        g = Path(a.out_dir) / f.name
        if not g.exists():
            missing.append(f.name)
            continue
        if f.suffix == '.json':
            A = dict(leaves(json.loads(f.read_text(encoding='utf-8'))))
            B = dict(leaves(json.loads(g.read_text(encoding='utf-8'))))
        else:
            da, db = pd.read_csv(f), pd.read_csv(g)
            A = {f'{i}/{c}': v for c in da.select_dtypes('number') for i, v in enumerate(da[c])}
            B = {f'{i}/{c}': v for c in db.select_dtypes('number') for i, v in enumerate(db[c])} if len(da) == len(db) else {}
        common = set(A) & set(B)
        diffs = []
        for k in common:
            x, y = A[k], B[k]
            if math.isnan(x) and math.isnan(y):
                continue
            if not math.isclose(x, y, rel_tol=a.rtol, abs_tol=1e-9):
                diffs.append((abs(x - y) / max(abs(x), 1e-12), k, x, y))
        diffs.sort(reverse=True)
        rep[f.name] = {'n_compared': len(common), 'n_only_saved': len(set(A) - set(B)), 'n_only_new': len(set(B) - set(A)),
                       'n_diff': len(diffs), 'top_diffs': [{'path': k, 'saved': x, 'new': y} for _, k, x, y in diffs[:8]]}
    Path(a.report_json).write_text(json.dumps({'missing_in_out': missing, 'files': rep}, indent=1), encoding='utf-8')
    for k, v in rep.items():
        print(f"{k:32s} compared={v['n_compared']:6d} diff={v['n_diff']:5d} only_saved={v['n_only_saved']} only_new={v['n_only_new']}")
    print('not regenerated:', missing)
    sys.exit(1 if missing else 0)


if __name__ == '__main__':
    main()
