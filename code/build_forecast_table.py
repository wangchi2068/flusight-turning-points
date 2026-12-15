"""Stream every individual-model submission (2023-24 to 2025-26) into one compact
parquet table of quantile forecasts, plus a per-file QA log.

    python3 code/build_forecast_table.py HUB_DIR OUT_DIR

Row filter (identical to the authors' ``score.extract_file``): target
``wk inc flu hosp``, output type ``quantile``, horizon 0-3, one row per
(reference_date, target_end_date, location, horizon) with the 23 standard
quantile levels as columns (first non-missing value on duplicate keys).
Rows lacking any of the 23 levels are dropped and counted in the QA log (the
authors' code would have kept them with NaN quantiles). Files are read one at
a time, so peak memory is that of a single submission plus the output table.

Outputs (OUT_DIR):
  forecasts_all.parquet        model, reference_date, target_end_date, location,
                               horizon, q010 ... q990 (float64)
  forecasts_qa_per_file.csv    one row per input file with row counts
  forecasts_qa_per_model.csv   one row per model
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from hub_io import LEV, LEV_KEY, META, QC, HubDataError, list_submissions, read_submission


def pivot_file(d):
    """Long rows of one file -> wide rows with the 23 standard levels; returns (wide, stats)."""
    st = {'n_quantile_rows': len(d)}
    d = d.dropna(subset=['output_type_id', 'value']).copy()
    d['q'] = d['output_type_id'].round(4).map(LEV_KEY)          # non-standard levels -> NaN
    st['n_nonstandard_level_rows'] = int(d['q'].isna().sum())
    d = d.dropna(subset=['q'])
    st['n_dup_key_level_rows'] = int(d.duplicated(META + ['q']).sum())
    wide = d.groupby(META + ['q'], sort=False)['value'].first().unstack('q')
    st['n_forecasts_any'] = len(wide)
    for c in QC:
        if c not in wide.columns:
            wide[c] = np.nan
    wide = wide[QC]
    complete = wide.notna().all(axis=1)
    st['n_forecasts_complete23'] = int(complete.sum())
    return wide[complete].reset_index(), st


def main(hub, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_submissions(hub)
    print(f'{len(files)} files, {len({m for m, _, _ in files})} models', flush=True)
    schema = pa.schema([('model', pa.string()), ('reference_date', pa.timestamp('ns')),
                        ('target_end_date', pa.timestamp('ns')), ('location', pa.string()),
                        ('horizon', pa.int8())] + [(c, pa.float64()) for c in QC])
    target = out_dir / 'forecasts_all.parquet'
    tmp = out_dir / 'forecasts_all.parquet.tmp'
    qa = []
    t0 = time.time()
    with pq.ParquetWriter(tmp, schema, compression='zstd') as w:
        for i, (model, f, fdate) in enumerate(files):
            d = read_submission(f)
            st = {'model': model, 'file': f.name, 'file_date': fdate, 'format': f.suffix[1:]}
            if d.empty:
                st.update({'n_quantile_rows': 0, 'n_forecasts_any': 0, 'n_forecasts_complete23': 0})
                qa.append(st)
                continue
            wide, s2 = pivot_file(d)
            st.update(s2)
            st['n_ref_dates'] = int(wide.reference_date.nunique()) if len(wide) else 0
            st['ref_date_matches_name'] = bool((wide.reference_date.dt.strftime('%Y-%m-%d') == fdate).all()) if len(wide) else True
            qa.append(st)
            if len(wide):
                wide.insert(0, 'model', model)
                wide['horizon'] = wide['horizon'].astype('int8')
                w.write_table(pa.Table.from_pandas(wide[['model'] + META + QC], schema=schema, preserve_index=False))
            if (i + 1) % 500 == 0:
                print(f'{i + 1}/{len(files)} files, {time.time() - t0:.0f}s', flush=True)
    tmp.replace(target)
    qa = pd.DataFrame(qa)
    qa.to_csv(out_dir / 'forecasts_qa_per_file.csv', index=False)
    pm = qa.groupby('model').agg(n_files=('file', 'size'), n_forecasts_any=('n_forecasts_any', 'sum'),
                                 n_forecasts_complete23=('n_forecasts_complete23', 'sum'),
                                 n_nonstandard_level_rows=('n_nonstandard_level_rows', 'sum'),
                                 n_dup_key_level_rows=('n_dup_key_level_rows', 'sum'))
    pm.to_csv(out_dir / 'forecasts_qa_per_model.csv')
    n = pq.ParquetFile(target).metadata.num_rows
    print(f'wrote {target} rows={n} models={len(pm)} in {time.time() - t0:.0f}s')
    if n != int(qa.n_forecasts_complete23.sum()):
        raise HubDataError('row count of parquet differs from the QA log')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
