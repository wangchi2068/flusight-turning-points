"""Frozen transfer. Run with Python 3.11 -I. Pinned downloads cached by git blob."""
from pathlib import Path
import hashlib
import requests
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'code/results/revision'
SHA = 'f90a7c9b7c7ae6febdc92399d2500f049df51a97'
REPO = 'CDCgov/rsv-forecast-hub'
H, E = 'wk inc rsv hosp', 'wk inc rsv prop ed visits'
KEY = ['location', 'target_end_date']
manifest = OUT / 'exp12_sources.csv'
if manifest.exists():
    sources = pd.read_csv(manifest)
else:
    tree = requests.get(f'https://api.github.com/repos/{REPO}/git/trees/{SHA}?recursive=1', timeout=30).json()['tree']
    sources = pd.DataFrame([dict(commit=SHA, path=i['path'], blob=i['sha']) for i in tree
                            if '/RSVHub-ensemble/' in i['path'] or i['path']=='target-data/time-series.parquet'])
assert len(sources)==42 and sources.commit.eq(SHA).all()
files = []
for row in sources.itertuples():
    path = ROOT / '.external' / row.blob / Path(row.path).name
    if path.exists():
        data = path.read_bytes()
    else:
        response = requests.get(f'https://raw.githubusercontent.com/{REPO}/{SHA}/{row.path}', timeout=30)
        response.raise_for_status()
        data = response.content
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==row.blob
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    files.append(path)

truth = pd.read_parquet(next(p for p in files if p.suffix=='.parquet'))
for c in ['as_of','target_end_date']:
    truth[c] = pd.to_datetime(truth[c])
truth = truth.set_index('as_of').sort_index()
last = truth.index.max()
final = truth.loc[last].query('target == @H').set_index(KEY).observation.rename('y')
f = pd.concat([pd.read_csv(p, dtype={'location':str}, parse_dates=['reference_date','target_end_date'])
               for p in files if p.suffix=='.csv'], ignore_index=True)
f = f.query('location != "US" and target == @H and 0 <= horizon <= 3 and output_type == "quantile"')
assert (f.target_end_date == f.reference_date + pd.to_timedelta(7*f.horizon,unit='D')).all()
q = f.pivot(index=['reference_date','horizon']+KEY, columns='output_type_id',values='value')
levels = q.columns.to_numpy(float)
np.testing.assert_allclose(levels,[.01,.025,*np.arange(1,20)/20,.975,.99])
assert len(q)==41*52*4 and np.isfinite(q.values).all() and (np.diff(q.values,axis=1)>=0).all()
q = q.reset_index()
parts = []
for ref, current in q.groupby('reference_date'):
    # Use one shared archived release for both surveillance streams.
    vintage = truth.index[truth.index < ref].max()
    snapshot = truth.loc[vintage]
    snapshot = snapshot.loc[snapshot.target_end_date < ref]
    hosp = snapshot.loc[snapshot.target==H].set_index(KEY).observation
    ed = snapshot.loc[snapshot.target==E].pivot(index='location',columns='target_end_date',values='observation')
    history = q.loc[(q.target_end_date>=ref-pd.Timedelta(days=56)) & (q.target_end_date<ref)].join(hosp,on=KEY)
    assert (history.reference_date < ref).all()
    residual = (np.log1p(history.observation)-np.log1p(history[.5])).groupby(history.location)
    b = residual.median().clip(-1.5,1.5).where(residual.count()>=6,0)
    lag = ed.reindex(index=current.location,columns=[ref-pd.Timedelta(days=d) for d in (21,14,7)]).to_numpy(float)
    growth = np.diff(np.log(np.maximum(lag,0)+.001),axis=1)
    current = current.assign(as_of=vintage,b56=current.location.map(b).fillna(0),ed_complete=np.isfinite(lag).all(axis=1),
                             ed_gate=(growth[:,1]>0)&(growth[:,1]>=growth[:,0]))
    parts.append(current)
rows = pd.concat(parts).join(final,on=KEY).dropna(subset=['y']).copy()
rows['active'] = rows.ed_gate & (rows.b56>0)
base = rows[levels].to_numpy(float)
new = base.copy()
mask = rows.active.to_numpy()
shift = rows.b56.to_numpy()[mask,None]*np.maximum(2*levels-1,0)
new[mask] = np.maximum.accumulate(np.clip(np.expm1(np.log1p(base[mask])+shift),0,1e6),axis=1)
new[:,:12] = base[:,:12]
assert np.all(new>=base-1e-9) and np.all(rows.as_of < rows.reference_date)
y = rows.y.to_numpy()[:,None]
for name,pred in [('original',base),('frozen',new)]:
    d = y-pred
    rows[name] = 2*np.mean(np.maximum(levels*d,(levels-1)*d),axis=1)
    lo,hi = pred[:,:11],pred[:,::-1][:,:11]
    check = (.5*np.abs(d[:,11])+((hi-lo)*levels[:11]+np.maximum(lo-y,0)+np.maximum(y-hi,0)).sum(axis=1))/11.5
    np.testing.assert_allclose(rows[name],check)
rows['season'] = rows.reference_date.dt.year-(rows.reference_date.dt.month<8).astype(int)
rows['delta'] = rows.frozen-rows.original
summary = []
for label,g in [('all',rows),*rows.groupby('season')]:
    rng = np.random.default_rng(20261215)
    boot = np.zeros((5000,2))
    for _,s in g.groupby('season'):
        sums = s.groupby('reference_date')[['delta','original']].sum().to_numpy()
        boot += sums[rng.integers(len(sums),size=(5000,len(sums)))].sum(axis=1)
    ci = np.percentile(-100*boot[:,0]/boot[:,1],[2.5,97.5])
    summary.append(dict(season_start=label,first=g.reference_date.min(),last=g.reference_date.max(),truth_as_of=last,
                        weeks=g.reference_date.nunique(),locations=g.location.nunique(),n=len(g),ed_complete=g.ed_complete.sum(),
                        active=g.active.sum(),original=g.original.mean(),frozen=g.frozen.mean(),delta=g.delta.mean(),
                        skill_pct=-100*g.delta.sum()/g.original.sum(),lo=ci[0],hi=ci[1]))
print(pd.DataFrame(summary).to_string(index=False))
print(rows.groupby('reference_date').agg({'as_of':'first','ed_complete':'sum','active':'sum','delta':'sum'}).to_string())
sources.to_csv(manifest,index=False)
rows.drop(columns=levels).to_csv(OUT/'exp12_rows.csv',index=False)
pd.DataFrame(summary).to_csv(OUT/'exp12_summary.csv',index=False)
