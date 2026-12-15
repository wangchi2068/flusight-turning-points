"""Verify the all-model scoring table against the manuscript / saved results.

    python3 code/verify_scoring_table.py HUB_DIR OUT_DIR RESULTS_DIR CHECKS_JSON [--independent RECOMPUTE_JSON]

Checks (FluSight-ensemble, 52 jurisdictions, seasons 2023-24 to 2025-26):
  * 17,674 rows; 180 events (168 peaks / 12 troughs); phase sizes 1,399 / 1,578 / 91 / 13,188 / 1,418
  * pre-peak 95% coverage 0.504 and WIS 253.1; 49.6% of observations above the upper bound
  * focal rule (Leading-ED upper-tail): all-phase WIS 65.16 -> 62.20; trigger rate; per-season deltas
  * agreement with results/leading_ed.json, results/rev_summary.json (to 1e-6) and the per-model
    table results/rev_per_model.csv (rows / WIS / coverage of the pre-peak rows of each model)
Exits non-zero if any check marked `required` fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import QC
from scoring_core import boot_ci, focal_rule, wis_cov

PH = ['turn_peak', 'post_peak', 'turn_trough', 'stable', 'shoulder']
EXPECTED_N = {'turn_peak': 1399, 'post_peak': 1578, 'turn_trough': 91, 'stable': 13188, 'shoulder': 1418}


def ensemble_headline(e, n_boot=5000):
    """Headline numbers of the ensemble panel from a scoring frame; also used by smoke_test.py."""
    s = e[(e.model == 'FluSight-ensemble') & (e.location != 'US') & (e.season < 2026)].reset_index(drop=True)
    Q = s[QC].to_numpy(float)
    y = s.y.to_numpy(float)
    b = s.b56.to_numpy(float)
    w0, c0 = wis_cov(Q, y)
    Qt, on = focal_rule(Q, b, s.ged0.to_numpy(float), s.ged1.to_numpy(float))
    w1, c1 = wis_cov(Qt, y)
    d = w1 - w0
    r = {'n_rows': int(len(s)), 'orig_all_wis': float(w0.mean()), 'focal_all_wis': float(w1.mean()),
         'focal_all_delta': float(d.mean()), 'trigger_rate': float(on.mean()), 'phases': {}, 'by_season': {}}
    for ph in PH:
        m = (s.ph4 == ph).to_numpy()
        r['phases'][ph] = {'n': int(m.sum()), 'orig_cov95': float(c0[m].mean()), 'orig_wis': float(w0[m].mean()),
                           'above_upper': float((y[m] > Q[m, 21]).mean()), 'below_lower': float((y[m] < Q[m, 1]).mean()),
                           'focal_cov95': float(c1[m].mean()), 'focal_wis': float(w1[m].mean())}
    cl = (s.season.astype(str) + '_' + s.location).to_numpy()
    if n_boot:
        r['focal_all_delta_ci'] = boot_ci(d, cl, B=n_boot)
    for se in (2023, 2024, 2025):
        m = (s.season == se).to_numpy()
        r['by_season'][str(se)] = {'n': int(m.sum()), 'delta': float(d[m].mean())}
    return r, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hub_dir')
    ap.add_argument('out_dir')
    ap.add_argument('results_dir')
    ap.add_argument('checks_json')
    ap.add_argument('--independent', default=None)
    a = ap.parse_args()
    out, res = Path(a.out_dir), Path(a.results_dir)
    e = pd.read_parquet(out / 'scoring_table.parquet')
    e['model'] = e.model.astype(str)
    checks = []

    def chk(name, got, exp, tol=0.0, required=True):
        ok = (got == exp) if tol == 0.0 else bool(abs(got - exp) <= tol)
        checks.append({'check': name, 'got': got, 'expected': exp, 'tol': tol, 'pass': bool(ok), 'required': required})

    r, s = ensemble_headline(e)
    chk('ensemble non-US rows', r['n_rows'], 17674)
    # events in the three scored seasons (non-US), detected on the final truth series
    from events import build_events
    from hub_io import read_truth, season_of
    hub = Path(a.hub_dir)
    tr = read_truth(hub)
    evs = build_events(tr, 0.20, 4)
    evs['season'] = season_of(pd.to_datetime(evs.event_date))
    evs = evs[(evs.location != 'US') & evs.season.isin([2023, 2024, 2025])]
    chk('events (non-US, 2023-25)', int(len(evs)), 180)
    chk('peaks', int((evs.type == 'peak').sum()), 168)
    chk('troughs', int((evs.type == 'trough').sum()), 12)
    for ph in PH:
        chk(f'phase size {ph}', r['phases'][ph]['n'], EXPECTED_N[ph])
    tp = r['phases']['turn_peak']
    chk('pre-peak coverage (0.504)', round(tp['orig_cov95'], 3), 0.504)
    chk('pre-peak WIS (253.1)', round(tp['orig_wis'], 1), 253.1)
    chk('pre-peak above-upper share (49.6%)', round(100 * tp['above_upper'], 1), 49.6)
    chk('pre-peak below-lower share (0.0%)', round(100 * tp['below_lower'], 1), 0.0)
    chk('all-phase WIS original (65.16)', round(r['orig_all_wis'], 2), 65.16)
    chk('all-phase WIS focal rule (62.20)', round(r['focal_all_wis'], 2), 62.20)
    chk('focal rule delta (-2.95)', round(r['focal_all_delta'], 2), -2.95)
    chk('pre-peak coverage focal (0.675)', round(tp['focal_cov95'], 3), 0.675)
    chk('pre-peak WIS focal (231.5)', round(tp['focal_wis'], 1), 231.5)

    led = json.loads((res / 'leading_ed.json').read_text(encoding='utf-8'))['arms']['ed_accel_upper']
    chk('vs leading_ed.json all_wis', r['focal_all_wis'], led['all_wis'], 1e-6)
    chk('vs leading_ed.json all_delta', r['focal_all_delta'], led['all_delta'], 1e-6)
    chk('vs leading_ed.json trigger_rate', r['trigger_rate'], led['trigger_rate'], 1e-9)
    for ph in PH:
        chk(f'vs leading_ed.json {ph} focal WIS', r['phases'][ph]['focal_wis'], led['phases'][ph]['wis'], 1e-6)
        chk(f'vs leading_ed.json {ph} focal cov95', r['phases'][ph]['focal_cov95'], led['phases'][ph]['cov95'], 1e-9)
    for se in ('2023', '2024', '2025'):
        chk(f'vs leading_ed.json season {se} delta', r['by_season'][se]['delta'], led['seasons'][se]['delta_wis'], 1e-6)
    lo, hi = r['focal_all_delta_ci']
    chk('bootstrap CI lower within 0.05 of authors', lo, led['all_delta_ci'][0], 0.05, required=False)
    chk('bootstrap CI upper within 0.05 of authors', hi, led['all_delta_ci'][1], 0.05, required=False)
    rs = json.loads((res / 'rev_summary.json').read_text(encoding='utf-8'))
    chk('vs rev_summary turn_peak cov95', tp['orig_cov95'], rs['turn_peak']['orig']['cov95'], 1e-9)
    chk('vs rev_summary turn_peak WIS', tp['orig_wis'], rs['turn_peak']['orig']['wis'], 1e-6)
    for ph in ('post_peak', 'turn_trough', 'stable'):
        chk(f'vs rev_summary {ph} WIS', r['phases'][ph]['orig_wis'], rs[ph]['orig']['wis'], 1e-6)

    # all-model comparison with the authors' per-model table (pre-peak rows, non-US, seasons < 2026)
    am = pd.read_csv(res / 'rev_per_model.csv')
    mine = (e[(e.ph4 == 'turn_peak') & (e.location != 'US') & (e.season < 2026)]
            .groupby('model').agg(n=('y', 'size'), wis0=('wis0', 'mean'), cov0=('cov95_0', 'mean')).reset_index())
    cmp_ = am[['model', 'n', 'wis0', 'cov0']].merge(mine, on='model', how='left', suffixes=('_auth', '_mine'))
    cmp_['n_equal'] = cmp_.n_auth == cmp_.n_mine
    cmp_['wis_close'] = (cmp_.wis0_auth - cmp_.wis0_mine).abs() < 1e-6 * cmp_.wis0_auth.abs().clip(lower=1)
    cmp_['cov_close'] = (cmp_.cov0_auth - cmp_.cov0_mine).abs() < 1e-9
    cmp_['identical'] = cmp_.n_equal & cmp_.wis_close & cmp_.cov_close
    cmp_.to_csv(Path(a.checks_json).with_name('per_model_vs_authors.csv'), index=False)
    chk('authors per-model table: models present in my table', int(cmp_.n_mine.notna().sum()), int(len(am)))
    # 14 of the 71 models differ because the original loader dropped states with FIPS codes below 10 for files without a
    # US row and never read parquet files (see data_manifest.md); 57 are identical in rows, WIS and coverage.
    chk('informational: models identical to the saved per-model table (14 differ by design, loader fix)', int(cmp_.identical.sum()), 57, required=False)
    n_ge200 = int((mine.n >= 200).sum())
    chk('models with >= 200 pre-peak rows (authors: 71)', n_ge200, 71, required=False)

    if a.independent:
        ind = json.loads(Path(a.independent).read_text(encoding='utf-8'))
        chk('vs independent recompute: all-phase delta', r['focal_all_delta'], ind['ed_all_delta'], 1e-9)
        chk('vs independent recompute: trigger rate', r['trigger_rate'], ind['trigger_rate'], 1e-12)

    outj = {'ensemble': r, 'checks': checks,
            'n_models_in_table': int(e.model.nunique()), 'n_rows_table': int(len(e)),
            'models_with_ge200_prepeak_rows': n_ge200,
            'per_model_identical_to_authors': int(cmp_.identical.sum()),
            'per_model_not_identical': cmp_.loc[~cmp_.identical, ['model', 'n_auth', 'n_mine', 'wis0_auth', 'wis0_mine']].to_dict('records')}
    Path(a.checks_json).write_text(json.dumps(outj, indent=1, default=float), encoding='utf-8')
    bad = [c for c in checks if not c['pass']]
    for c in checks:
        print(('PASS ' if c['pass'] else 'FAIL ') + c['check'], c['got'], '(expected', c['expected'], ')')
    req_bad = [c for c in bad if c['required']]
    print(f'{len(checks) - len(bad)}/{len(checks)} checks passed; {len(req_bad)} required failures')
    sys.exit(1 if req_bad else 0)


if __name__ == '__main__':
    main()
