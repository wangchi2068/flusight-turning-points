"""Rebuild the historical (real-time) truth snapshots from the FluSight hub git history.

    python3 code/build_vintages.py HUB_DIR STUDY_DIR [--cutoff-days 3] [--max-staleness-days 14]

The hub commits an updated copy of ``target-data/target-hospital-admissions.csv`` (and, since
September 2025, ``target-data/target-ed-visits-prop.csv``) roughly every Wednesday. For each
forecast origin (reference_date, a Saturday) the snapshot that a forecaster could have seen is the
latest version committed on the hub's main (first-parent) history on or before
``reference_date - cutoff_days`` (default 3 days = the Wednesday submission deadline; the date of
the commit is compared in UTC).

  hospital snapshots : reference dates of FluSight-ensemble files in seasons 2024-25 and 2025-26 (expected 55)
  ED snapshots       : reference dates of FluSight-ensemble files in season 2025-26            (expected 28)

Outputs
  STUDY_DIR/vintages/{blob_sha}.csv       raw file content at that commit (deduplicated by blob)
  STUDY_DIR/vintages/manifest.json        {"YYYY-MM-DD": blob_sha}   (format read by vintage_sensitivity.py / leading_ed.py)
  STUDY_DIR/vintages/manifest_detail.csv  reference_date, cutoff, commit, commit_utc, blob_sha, staleness, n_rows, last_date ...
  STUDY_DIR/vintages_ed/...               same for the ED file

The script raises (non-zero exit) when a snapshot cannot be obtained: no commit before the cutoff,
a commit older than --max-staleness-days, an unreadable blob, a snapshot containing data later than
its reference date, or an unexpected number of reference dates. Nothing is skipped silently.
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import PINNED_HUB_COMMIT, HubDataError, list_submissions, read_truth, season_of

SPECS = {
    'hosp': {'path': 'target-data/target-hospital-admissions.csv', 'dir': 'vintages', 'seasons': (2024, 2025),
             'expected': 55, 'n_loc': 53, 'min_loc': 53},
    'ed': {'path': 'target-data/target-ed-visits-prop.csv', 'dir': 'vintages_ed', 'seasons': (2025,),
           'expected': 28, 'n_loc': 52, 'min_loc': 45},
}


def git(hub, *args, binary=False):
    r = subprocess.run(['git', '-C', str(hub), *args], capture_output=True)
    if r.returncode != 0:
        raise HubDataError(f'git {" ".join(args)} failed: {r.stderr.decode(errors="replace").strip()}')
    return r.stdout if binary else r.stdout.decode()


def file_history(hub, path):
    """[(commit, commit time UTC)] newest first, on the first-parent history of the pinned commit."""
    out = git(hub, 'log', '--first-parent', '--format=%H\t%cI', PINNED_HUB_COMMIT, '--', path)
    rows = []
    for line in out.splitlines():
        c, t = line.split('\t')
        rows.append((c, pd.Timestamp(t).tz_convert('UTC')))
    if not rows:
        raise HubDataError(f'No git history for {path}: is the clone complete? Run code/fetch_hub.py (it unshallows).')
    return rows


def reference_dates(hub, seasons):
    fs = [d for m, _, d in list_submissions(hub, models={'FluSight-ensemble'})]
    ts = pd.Series(pd.to_datetime(sorted(set(fs))))
    return [d for d in ts[season_of(ts).isin(seasons)]]


def build(hub, study, kind, cutoff_days, max_stale):
    sp = SPECS[kind]
    out = Path(study) / sp['dir']
    out.mkdir(parents=True, exist_ok=True)
    refs = reference_dates(hub, sp['seasons'])
    if len(refs) != sp['expected']:
        raise HubDataError(f'{kind}: found {len(refs)} reference dates for seasons {sp["seasons"]}, expected {sp["expected"]}')
    hist = file_history(hub, sp['path'])
    final = pd.read_csv(Path(hub) / sp['path'], dtype={'location': str})
    final_locs = {kind: set(final.location.str.zfill(2))}
    manifest, detail, errors = {}, [], []
    for rd in refs:
        cutoff = (rd - pd.Timedelta(days=cutoff_days)).date()
        cand = [(c, t) for c, t in hist if t.date() <= cutoff]
        if not cand:
            errors.append(f'{kind} {rd.date()}: no commit of {sp["path"]} on or before {cutoff} '
                          f'(earliest commit in history: {hist[-1][1].date()})')
            continue
        commit, t = cand[0]
        stale = (pd.Timestamp(cutoff) - pd.Timestamp(t.date())).days
        if stale > max_stale:
            errors.append(f'{kind} {rd.date()}: newest commit {commit[:8]} is {stale} days older than the cutoff {cutoff}')
            continue
        blob = git(hub, 'rev-parse', f'{commit}:{sp["path"]}').strip()
        raw = git(hub, 'show', f'{commit}:{sp["path"]}', binary=True)
        df = pd.read_csv(io.BytesIO(raw), dtype={'location': str}, parse_dates=['date'])
        missing_cols = {'date', 'location', 'value'} - set(df.columns)
        if missing_cols or df.empty:
            errors.append(f'{kind} {rd.date()}: snapshot {commit[:8]} unreadable (missing {missing_cols}, rows {len(df)})')
            continue
        last = df.date.max()
        if last > rd:
            errors.append(f'{kind} {rd.date()}: snapshot {commit[:8]} contains data up to {last.date()}, later than the reference date')
            continue
        f = out / f'{blob}.csv'
        if not f.exists():
            f.write_bytes(raw)
        manifest[str(rd.date())] = blob
        detail.append({'reference_date': str(rd.date()), 'cutoff': str(cutoff), 'commit': commit, 'commit_utc': t.isoformat(),
                       'blob_sha': blob, 'staleness_days': stale, 'n_rows': len(df), 'n_locations': df.location.nunique(),
                       'missing_locations': ' '.join(sorted(final_locs[kind] - set(df.location.str.zfill(2)))),
                       'last_data_date': str(last.date()), 'last_data_lag_days': (rd - last).days})
    if errors:
        raise HubDataError(f'{kind}: {len(errors)} snapshot(s) could not be built:\n  ' + '\n  '.join(errors))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    det = pd.DataFrame(detail)
    det.to_csv(out / 'manifest_detail.csv', index=False)
    # A snapshot may legitimately lack a jurisdiction that was added to the series later (e.g. Missouri in the
    # ED file); that is part of what was knowable in real time and is recorded in manifest_detail.csv. Only a
    # large shortfall is treated as a data problem.
    bad_loc = det[det.n_locations < sp['min_loc']]
    if len(bad_loc):
        raise HubDataError(f'{kind}: snapshots with fewer than {sp["min_loc"]} locations:\n{bad_loc[["reference_date","n_locations"]]}')
    return det


def revision_check(hub, study, kind, det):
    """Informational: how far snapshot values are from the final (pinned-commit) series."""
    if kind != 'hosp':
        return {}
    final = read_truth(hub).set_index(['date', 'location']).value
    out = Path(study) / SPECS[kind]['dir']
    diffs = []
    for blob in det.blob_sha.unique():
        s = pd.read_csv(out / f'{blob}.csv', dtype={'location': str}, parse_dates=['date']).set_index(['date', 'location']).value
        j = pd.concat([s.rename('snap'), final.rename('final')], axis=1, join='inner')
        diffs.append(float((j.snap != j.final).mean()))
    return {'share_of_cells_revised_after_snapshot_mean': float(pd.Series(diffs).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hub_dir')
    ap.add_argument('study_dir')
    ap.add_argument('--cutoff-days', type=int, default=3)
    ap.add_argument('--max-staleness-days', type=int, default=14)
    a = ap.parse_args()
    summary = {}
    for kind in ('hosp', 'ed'):
        det = build(a.hub_dir, a.study_dir, kind, a.cutoff_days, a.max_staleness_days)
        summary[kind] = {'n_reference_dates': int(len(det)), 'n_unique_snapshots': int(det.blob_sha.nunique()),
                         'staleness_days_max': int(det.staleness_days.max()), 'staleness_days_mean': float(det.staleness_days.mean()),
                         'last_data_lag_days_values': sorted(det.last_data_lag_days.unique().tolist()),
                         **revision_check(a.hub_dir, a.study_dir, kind, det)}
        print(kind, summary[kind])
    (Path(a.study_dir) / 'vintages_build_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
