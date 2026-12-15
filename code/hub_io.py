"""Strict readers for the FluSight hub files used by the data-preparation scripts.

Every function raises an explicit, actionable error when an input is missing or
malformed; nothing is skipped silently. The authors' original loaders
(``pass1.py`` etc.) are left as they were except for the same error policy.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

PINNED_HUB_COMMIT = '2eb3924b079a4e4ea2a8efa920c26cce5933a634'
HUB_URL = 'https://github.com/cdcepi/FluSight-forecast-hub.git'

LEV = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99])
QC = [f"q{int(round(l * 1000)):03d}" for l in LEV]
LEV_KEY = {round(float(l), 4): c for l, c in zip(LEV, QC)}
META = ['reference_date', 'target_end_date', 'location', 'horizon']
TARGET = 'wk inc flu hosp'
SEASONS = (2023, 2024, 2025)          # 2023-24, 2024-25, 2025-26 (season = year of 1 August start)
# File-name dates fetched: the three complete seasons plus the partial 2026-27 season (season label 2026),
# which the authors' own scripts use only for the event-definition check (event_sensitivity.py) and which
# the main summaries exclude (season < 2026).
WINDOW = ('2023-10-01', '2026-12-31')

_FILE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2}) ?-.+\.(csv|parquet)$')


class HubDataError(RuntimeError):
    """Raised when hub data are missing or inconsistent."""


def require_file(path, hint=''):
    p = Path(path)
    if not p.is_file():
        raise HubDataError(f'Required file not found: {p}. {hint}'.strip())
    if p.stat().st_size == 0:
        raise HubDataError(f'Required file is empty: {p}. {hint}'.strip())
    return p


def require_dir(path, hint=''):
    p = Path(path)
    if not p.is_dir():
        raise HubDataError(f'Required directory not found: {p}. {hint}'.strip())
    return p


def list_submissions(hub, window=WINDOW, models=None):
    """All (model, file) submission pairs whose file-name date lies in `window`.

    Both .csv and .parquet files are returned (the hub stores later weeks of a
    few models as parquet). Files whose names do not start with a date are an
    error, because the authors' glob would otherwise hide them.
    """
    mo = require_dir(Path(hub) / 'model-output', 'Run code/fetch_hub.py first.')
    out = []
    for mdir in sorted(p for p in mo.iterdir() if p.is_dir()):
        if models is not None and mdir.name not in models:
            continue
        for f in sorted(mdir.iterdir()):
            if f.suffix not in ('.csv', '.parquet'):
                continue
            m = _FILE_RE.match(f.name)
            if not m:
                raise HubDataError(f'Unexpected submission file name: {f}')
            if window[0] <= m.group(1) <= window[1]:
                out.append((mdir.name, f, m.group(1)))
    if not out:
        raise HubDataError(f'No submission files found under {mo}; run code/fetch_hub.py.')
    return out


def read_submission(path):
    """One submission file -> long frame of hospital-admission quantile rows, horizons 0-3."""
    cols = ['reference_date', 'target', 'horizon', 'location', 'target_end_date',
            'output_type', 'output_type_id', 'value']
    path = require_file(path)
    if path.suffix == '.parquet':
        d = pd.read_parquet(path, columns=cols)
    else:
        d = pd.read_csv(path, usecols=cols, dtype={'location': str, 'output_type_id': str})
    d = d[(d.target == TARGET) & (d.output_type == 'quantile')]
    d = d[(d.horizon >= 0) & (d.horizon <= 3)].copy()
    d['location'] = d['location'].astype(str)
    d['output_type_id'] = pd.to_numeric(d['output_type_id'], errors='coerce')
    d['value'] = pd.to_numeric(d['value'], errors='coerce')
    d['reference_date'] = pd.to_datetime(d['reference_date'])
    d['target_end_date'] = pd.to_datetime(d['target_end_date'])
    return d


def read_truth(hub):
    p = require_file(Path(hub) / 'target-data' / 'target-hospital-admissions.csv',
                     'Run code/fetch_hub.py first.')
    t = pd.read_csv(p, parse_dates=['date'], dtype={'location': str})
    t['location'] = t['location'].astype(str)
    return t[['date', 'location', 'value']].drop_duplicates(['date', 'location'])


def read_ed(hub):
    p = require_file(Path(hub) / 'target-data' / 'target-ed-visits-prop.csv',
                     'Run code/fetch_hub.py first.')
    ed = pd.read_csv(p, parse_dates=['date'], dtype={'location': str})
    ed['location'] = ed['location'].str.zfill(2)
    return ed.drop_duplicates(['date', 'location']).sort_values(['location', 'date'])


def season_of(ts):
    """Season label = calendar year in which the season starts (1 August)."""
    return ts.dt.year.where(ts.dt.month >= 8, ts.dt.year - 1)
