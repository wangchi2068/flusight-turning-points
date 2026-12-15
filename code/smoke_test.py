"""Small end-to-end check that runs in well under a minute: FluSight-ensemble files only.

    FLUSIGHT_STUDY=/path/to/study python3 code/smoke_test.py [HUB_DIR]

It rebuilds the ensemble scoring frame from the hub files and compares the headline numbers of the
manuscript with their expected values: 17,674 subnational forecasts; phase sizes 1,399 / 1,578 / 91 /
13,188 / 1,418; pre-peak 95% coverage 0.504 and WIS 253.1; all-phase WIS 65.16 -> 62.20 under the
Leading-ED upper-tail rule. It also checks that the loaders fail loudly on missing inputs.
Exit status is non-zero on any mismatch.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_forecast_table import pivot_file
from build_scoring_table import label_and_score
from hub_io import META, HubDataError, list_submissions, read_submission, read_truth
from verify_scoring_table import EXPECTED_N, ensemble_headline

import pyarrow  # noqa: F401  (build_forecast_table writes parquet; fail early if the dependency is missing)


def expect(name, got, want, failures):
    ok = got == want
    print(('PASS ' if ok else 'FAIL ') + f'{name}: {got} (expected {want})')
    if not ok:
        failures.append(name)


def main():
    if len(sys.argv) > 1:
        hub = Path(sys.argv[1])
    else:
        from paths import P
        hub = Path(P('hub'))
    failures = []

    # 1. loaders raise explicit errors instead of skipping
    for name, fn in (('missing model-output dir', lambda: list_submissions(hub / 'no-such-dir')),
                     ('missing truth file', lambda: read_truth(hub / 'no-such-dir')),
                     ('missing submission file', lambda: read_submission(hub / 'no-such-file.csv'))):
        try:
            fn()
        except HubDataError as e:
            print(f'PASS {name}: HubDataError ({str(e)[:60]}...)')
        else:
            print(f'FAIL {name}: no error raised')
            failures.append(name)

    # 2. ensemble-only scoring frame
    parts = []
    for model, f, _ in list_submissions(hub, models={'FluSight-ensemble'}):
        wide, _st = pivot_file(read_submission(f))
        wide.insert(0, 'model', model)
        parts.append(wide[['model'] + META + [c for c in wide.columns if c.startswith('q')]])
    F = pd.concat(parts, ignore_index=True)
    e, _ = label_and_score(F, hub)
    r, _ = ensemble_headline(e, n_boot=0)
    expect('subnational ensemble rows', r['n_rows'], 17674, failures)
    for ph, n in EXPECTED_N.items():
        expect(f'phase size {ph}', r['phases'][ph]['n'], n, failures)
    tp = r['phases']['turn_peak']
    expect('pre-peak coverage', round(tp['orig_cov95'], 3), 0.504, failures)
    expect('pre-peak WIS', round(tp['orig_wis'], 1), 253.1, failures)
    expect('all-phase WIS, original', round(r['orig_all_wis'], 2), 65.16, failures)
    expect('all-phase WIS, Leading-ED upper-tail rule', round(r['focal_all_wis'], 2), 62.20, failures)
    if failures:
        print(f'SMOKE TEST FAILED: {failures}')
        sys.exit(1)
    print('SMOKE TEST PASSED')


if __name__ == '__main__':
    main()
