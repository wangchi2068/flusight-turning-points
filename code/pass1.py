import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from paths import P, F
import pandas as pd, numpy as np
from score import extract_file
from hub_io import list_submissions, read_truth
truth=read_truth(P('hub'))                       # raises HubDataError if the hub is not fetched
files=[f for _,f,_ in list_submissions(P('hub'))]   # csv and parquet; raises if none found
dfs=[]; bad=0; t0=time.time()
for i,f in enumerate(files):
    r=extract_file(f,truth,Path(f).parent.name)     # any read/parse error propagates (no silent skipping)
    if r is not None and len(r): dfs.append(r)
    if (i+1)%800==0: print(i+1,"files",round(time.time()-t0),"s",flush=True)
if not dfs: raise SystemExit('pass1: no forecasts could be scored; check FLUSIGHT_STUDY/hub')
df=pd.concat(dfs,ignore_index=True)
df["hw50_log"]=(np.log1p(df["q75"])-np.log1p(df["q25"]))/2
df.to_pickle(P('out/forecasts.pkl'))
print("rows",len(df),"bad",bad,"models",df.model.nunique(),"secs",round(time.time()-t0))
print(df.groupby(df.reference_date.dt.year).size().to_string())
