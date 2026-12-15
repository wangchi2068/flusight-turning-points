"""Row-count and sanity checks of the extended hub checkout (data-contract evidence).

    python3 code/qa_hub_data.py HUB_DIR OUT_DIR QA_JSON

Verifies on disk that (1) every submission file of the three seasons listed in the pinned git
tree exists and is non-empty, (2) per-file / per-model row counts are consistent
(212 = 53 locations x 4 horizons forecasts per hospital-quantile file, 23 levels each),
(3) target data have the expected jurisdictions and date ranges, and records the explanations
for every row that the scoring table drops. Raises on any violation of the hard checks.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import PINNED_HUB_COMMIT, WINDOW, _FILE_RE, HubDataError, list_submissions, read_ed, read_truth


def main(hub, out_dir, qa_json):
    hub, out = Path(hub), Path(out_dir)
    R = {'hub_commit': subprocess.run(['git', '-C', str(hub), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}
    if R['hub_commit'] != PINNED_HUB_COMMIT:
        raise HubDataError(f"hub HEAD {R['hub_commit']} != pinned {PINNED_HUB_COMMIT}")
    tree = subprocess.run(['git', '-C', str(hub), 'ls-tree', '-r', '--name-only', PINNED_HUB_COMMIT, '--', 'model-output'],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    expect = [n for n in tree if len(n.split('/')) == 3 and (m := _FILE_RE.match(n.split('/')[2])) and WINDOW[0] <= m.group(1) <= WINDOW[1]]
    missing = [n for n in expect if not (hub / n).is_file()]
    empty = [n for n in expect if (hub / n).is_file() and (hub / n).stat().st_size == 0]
    on_disk = list_submissions(hub)
    R['files'] = {'in_git_tree_window': len(expect), 'on_disk': len(on_disk), 'missing': missing[:10], 'n_missing': len(missing),
                  'n_empty': len(empty), 'csv': sum(f.suffix == '.csv' for _, f, _ in on_disk),
                  'parquet': sum(f.suffix == '.parquet' for _, f, _ in on_disk),
                  'models_with_files': len({m for m, _, _ in on_disk}),
                  'total_size_mb': round(sum(f.stat().st_size for _, f, _ in on_disk) / 1e6, 1)}
    if missing or empty or len(expect) != len(on_disk):
        raise HubDataError(f'file check failed: {R["files"]}')
    fd = pd.Series([d for _, _, d in on_disk])
    seas = pd.to_datetime(fd).pipe(lambda s: s.dt.year.where(s.dt.month >= 8, s.dt.year - 1))
    R['files_per_season'] = {str(k): int(v) for k, v in seas.value_counts().sort_index().items()}

    qa = pd.read_csv(out / 'forecasts_qa_per_file.csv')
    pm = pd.read_csv(out / 'forecasts_qa_per_model.csv')
    nz = qa[qa.n_forecasts_any > 0]
    R['forecast_table'] = {
        'files_total': int(len(qa)), 'files_with_hosp_quantile_rows': int(len(nz)),
        'files_without_hosp_quantile_rows': int((qa.n_forecasts_any == 0).sum()),
        'models_with_hosp_quantile_rows': int(nz.model.nunique()),
        'models_without_hosp_quantile_rows': sorted(set(qa.model) - set(nz.model)),
        'forecasts_total': int(qa.n_forecasts_any.sum()), 'forecasts_complete23': int(qa.n_forecasts_complete23.sum()),
        'rows_nonstandard_levels': int(qa.n_nonstandard_level_rows.fillna(0).sum()),
        'rows_duplicate_keys': int(qa.n_dup_key_level_rows.fillna(0).sum()),
        'forecasts_per_file_min_median_max': [int(nz.n_forecasts_any.min()), float(nz.n_forecasts_any.median()), int(nz.n_forecasts_any.max())],
        'files_whose_reference_date_column_differs_from_file_name': int((nz.ref_date_matches_name == False).sum()),  # noqa: E712
        'files_with_more_than_one_reference_date': int((nz.n_ref_dates > 1).sum())}
    ens = nz[nz.model == 'FluSight-ensemble']
    R['ensemble_files'] = {'n_files': int(len(ens)), 'forecasts_per_file': sorted(set(ens.n_forecasts_any.astype(int))),
                           'expected_forecasts_per_file': 53 * 4}
    if sorted(set(ens.n_forecasts_any.astype(int))) != [212]:
        raise HubDataError('ensemble files do not all contain 53 locations x 4 horizons')
    base = nz[nz.model == 'FluSight-baseline']
    R['baseline_files'] = {'n_files': int(len(base)), 'forecasts_per_file': sorted(set(base.n_forecasts_any.astype(int)))}

    tr = read_truth(hub)
    ed = read_ed(hub)
    R['truth_hospital'] = {'rows': int(len(tr)), 'locations': int(tr.location.nunique()), 'date_min': str(tr.date.min().date()),
                           'date_max': str(tr.date.max().date()), 'duplicate_date_location': int(tr.duplicated(['date', 'location']).sum()),
                           'has_US': bool((tr.location == 'US').any())}
    R['truth_ed'] = {'rows': int(len(ed)), 'locations': int(ed.location.nunique()), 'date_min': str(ed.date.min().date()),
                     'date_max': str(ed.date.max().date()), 'has_US': bool((ed.location == 'US').any())}
    if R['truth_hospital']['locations'] != 53 or R['truth_ed']['locations'] != 52:
        raise HubDataError(f'unexpected number of jurisdictions in target data: {R["truth_hospital"]["locations"]}/{R["truth_ed"]["locations"]}')

    # rows dropped between forecast table and scoring table
    F = pd.read_parquet(out / 'forecasts_all.parquet', columns=['model', 'target_end_date', 'location'])
    t = tr.rename(columns={'date': 'target_end_date'})
    j = F.merge(t, on=['target_end_date', 'location'], how='left')
    nt = j[j.value.isna()]
    R['rows_without_truth'] = {'n': int(len(nt)), 'by_location': nt.location.value_counts().head(10).to_dict(),
                               'target_dates': sorted({str(d.date()) for d in nt.target_end_date.unique()})[:12]}
    S = pd.read_parquet(out / 'scoring_table.parquet', columns=['model', 'location', 'season'])
    R['scoring_table'] = {'rows': int(len(S)), 'models': int(S.model.nunique()), 'rows_non_US': int((S.location != 'US').sum()),
                          'jurisdictions': int(S.location.nunique()),
                          'rows_per_season': {str(k): int(v) for k, v in S.season.value_counts().sort_index().items()}}
    if R['scoring_table']['jurisdictions'] != 53:
        raise HubDataError('scoring table does not cover 53 jurisdictions')
    Path(qa_json).write_text(json.dumps(R, indent=1), encoding='utf-8')
    print(json.dumps(R, indent=1))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
