"""Rebuild pinned first-parent snapshots and replay the ensemble rule on identical rows."""
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import build_vintages as bv
import revlib as r


def forecast_times():
    path = 'model-output/FluSight-ensemble'
    log = bv.git(r.HUB, 'log', '--first-parent', '--format=@%H %cI', '--name-only',
                 bv.PINNED_HUB_COMMIT, '--', path)
    first = {}
    for line in log.splitlines():
        if line.startswith('@'):
            sha, t = line[1:].split()
        elif line.startswith(path + '/'):
            first[Path(line).name[:10]] = (sha, pd.Timestamp(t).tz_convert('UTC'))
    return first


def values(df):
    s = df.set_index(['location', 'date']).value
    assert s.index.is_unique
    return s.dropna().astype(float)


def snapshots(panel):
    first = forecast_times()
    details, latest, series = [], [], {}
    for kind, spec in bv.SPECS.items():
        det = bv.build(r.HUB, r.HUB.parent, kind, 3, 14)
        prior = pd.read_csv(r.RES.parent / 'data_prep' / f'vintages_{kind}_manifest_detail.csv')
        fields = ['reference_date', 'commit', 'commit_utc', 'blob_sha']
        pd.testing.assert_frame_equal(det[fields], prior[fields])
        final = values(r.hosp_series() if kind == 'hosp' else r.ed_series())
        series[kind, 'final'] = final
        for row in det.itertuples(index=False):
            key = row.reference_date
            t = pd.Timestamp(row.commit_utc)
            sha, ft = first[key]
            end = pd.Timestamp(row.cutoff, tz='UTC') + pd.Timedelta(days=1)
            assert t < end and row.last_data_lag_days >= 7
            path = r.HUB.parent / spec['dir'] / (row.blob_sha + '.csv')
            data = path.read_bytes()
            assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == row.blob_sha
            s = values(pd.read_csv(path, parse_dates=['date'], dtype={'location': str}))
            series[kind, key] = s
            locs = sorted(panel.loc[panel.ref_key == key, 'location'].unique())
            idx = pd.MultiIndex.from_product([locs, [pd.Timestamp(key) - pd.Timedelta(days=7)]])
            v, f = s.reindex(idx).to_numpy(), final.reindex(idx).to_numpy()
            paired = np.isfinite(v) & np.isfinite(f)
            late = np.isnan(v) & np.isfinite(f)
            changed = paired & (v != f)
            latest.append(pd.DataFrame(dict(kind=kind, reference_date=key, location=locs,
                                            vintage=v, final=f, late=late, revised=changed)))
            details.append(dict(kind=kind, **row._asdict(), forecast_commit=sha, forecast_utc=ft,
                                hours_before_forecast=(ft-t).total_seconds()/3600,
                                n_panel=len(locs), n_paired=paired.sum(), n_late=late.sum(),
                                n_revised=changed.sum(), n_missing_final=np.isnan(f).sum(),
                                sum_absolute_revision=np.abs(v[paired]-f[paired]).sum()))
    audit = pd.DataFrame(details)
    audit.to_csv(r.RES / 'exp9_timestamps.csv', index=False)
    pd.concat(latest).to_csv(r.RES / 'exp9_latest.csv', index=False)
    print(audit.groupby('kind').agg({'hours_before_forecast':'min','n_paired':'sum','n_late':'sum',
                                     'n_revised':'sum','n_missing_final':'sum'}).to_string())
    return series


def replay(panel, series):
    records = []
    for key, sub in panel.groupby('ref_key'):
        rd = pd.Timestamp(key)
        lag = (rd-panel.target_end_date).dt.days
        hist = panel.loc[lag.between(7, 56)]
        ix = pd.MultiIndex.from_frame(hist[['location','target_end_date']])
        loc = sub.location.drop_duplicates().to_numpy()
        z = pd.DataFrame(index=loc)
        for mode in ['final', 'rt']:
            src = key if mode == 'rt' else 'final'
            y = series['hosp', src].reindex(ix).to_numpy()
            residual = np.log1p(y) - np.log1p(hist.q500)
            grp = residual.groupby(hist.location)
            z['n_'+mode] = grp.count().reindex(loc, fill_value=0)
            z['b_'+mode] = grp.median().clip(-1.5, 1.5).where(grp.count() >= 6, 0).reindex(loc, fill_value=0)
            ed = series.get(('ed', src), series['ed', 'final'])
            idx = pd.MultiIndex.from_product([loc, rd-pd.to_timedelta([7,14,21],unit='D')])
            logs = np.log(ed.reindex(idx).to_numpy().reshape(-1,3).clip(min=0)+.001)
            z['g0_'+mode], z['g1_'+mode] = -np.diff(logs, axis=1).T
        records.append(z.assign(ref_key=key).rename_axis('location').reset_index())
    df = panel.merge(pd.concat(records), on=['ref_key','location'], validate='many_to_one', how='left')
    for a,b in [('b_final','b56'),('g0_final','ged0'),('g1_final','ged1')]:
        np.testing.assert_allclose(df[a],df[b],atol=1e-12)
    return df


def evaluate(df):
    Q, y = df[r.QC].to_numpy(float), df.y.to_numpy(float)
    base = r.score_rows(Q, y)['wis']
    np.testing.assert_allclose(base, df.wis0, atol=1e-10)
    scores = {'original': base}
    boot = r.Boot(df)
    rows = []
    for name, b, g in [('final','final','final'),('hospital','rt','final'),('joint','rt','rt')]:
        q, on = r.apply_spec(df,Q,bcol='b_'+b,ged0=df['g0_'+g].to_numpy(),ged1=df['g1_'+g].to_numpy())
        scores[name] = r.score_rows(q,y)['wis']
        df['on_'+name] = on
    for scope, mask in [('2024-26',np.ones(len(df),bool)),('2024-25',df.season.to_numpy()==2024),
                        ('2025-26',df.season.to_numpy()==2025)]:
        for name in ['final','hospital','joint']:
            if name == 'joint' and scope != '2025-26':
                continue
            on = df['on_'+name].to_numpy()[mask]
            g = 'rt' if name == 'joint' else 'final'
            available = df.loc[mask,['g0_'+g,'g1_'+g]].notna().all(axis=1)
            for comparator in ['original','final','hospital'][:['final','hospital','joint'].index(name)+1]:
                diff = scores[name]-scores[comparator]
                rows.append(dict(scope=scope,inputs=name,comparator=comparator,n=mask.sum(),
                                 weeks=df.loc[mask,'ref_key'].nunique(),wis=scores[name][mask].mean(),
                                 comparator_wis=scores[comparator][mask].mean(),trigger=on.mean(),
                                 trigger_flips=(on!=df.on_final.to_numpy()[mask]).sum(),
                                 ed_available=available.sum(),ed_share=available.mean(),
                                 **boot.ratio('week',diff,mask=mask)))
    out = pd.DataFrame(rows)
    out.to_csv(r.RES / 'exp9_week.csv',index=False)
    print(out[['scope','inputs','comparator','n','trigger','ed_share','est','lo','hi']].to_string(index=False))


if __name__ == '__main__':
    assert bv.git(r.HUB,'rev-parse','HEAD').strip() == bv.PINNED_HUB_COMMIT
    assert bv.git(r.HUB,'rev-parse','--is-shallow-repository').strip() == 'false'
    panel = r.ensemble_panel().query('season >= 2024').reset_index(drop=True)
    evaluate(replay(panel, snapshots(panel)))
