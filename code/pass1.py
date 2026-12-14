import sys, glob, time, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from paths import P, F
import pandas as pd, numpy as np
from score import extract_file
truth=pd.read_csv(P('hub/target-data/target-hospital-admissions.csv'))
truth['date']=pd.to_datetime(truth['date']); truth['location']=truth['location'].astype(str)
truth=truth[['date','location','value']].drop_duplicates(['date','location'])
files=sorted(glob.glob(P('hub/model-output/*/*.csv')))
dfs=[]; bad=0; t0=time.time()
for i,f in enumerate(files):
    try:
        r=extract_file(f,truth,Path(f).parent.name)
        if r is not None and len(r): dfs.append(r)
    except Exception as e:
        bad+=1
        print("ERR", f, repr(e), flush=True)
    if (i+1)%800==0: print(i+1,"files",round(time.time()-t0),"s",flush=True)
df=pd.concat(dfs,ignore_index=True)
df["hw50_log"]=(np.log1p(df["q75"])-np.log1p(df["q25"]))/2
df.to_pickle(P('out/forecasts.pkl'))
print("rows",len(df),"bad",bad,"models",df.model.nunique(),"secs",round(time.time()-t0))
print(df.groupby(df.reference_date.dt.year).size().to_string())
