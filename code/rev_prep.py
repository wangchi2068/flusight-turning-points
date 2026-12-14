from paths import P, F
import pandas as pd, numpy as np, time
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]
df=pd.read_pickle(P('out/scored.pkl')).reset_index(drop=True)
df['med_log']=np.log1p(df['median'].to_numpy(float))
df['r']=np.log1p(df.y.to_numpy(float))-df.med_log
df['ref_i']=df.reference_date.values.astype('datetime64[D]').astype(np.int64)

def est_b(window, by_h=False, minn=6):
    keys=['model','location']+(['horizon'] if by_h else [])
    out=[]
    for k,g in df.groupby(keys,sort=False):
        g=g.sort_values('target_end_date')
        tgt=g.target_end_date.values.astype('datetime64[D]').astype(np.int64)
        rr=g.r.to_numpy(float); hw=g.hw50_log.to_numpy(float)
        refs=g.reference_date.values.astype('datetime64[D]').astype(np.int64)
        for r0 in np.unique(refs):
            lo=np.searchsorted(tgt,r0-window,'left'); hi=np.searchsorted(tgt,r0,'left')
            if hi-lo>=minn:
                b=float(np.nanmedian(rr[lo:hi])); h=float(np.nanmedian(hw[lo:hi]))
                s=float(np.clip(np.nanmedian(np.abs(rr[lo:hi]))/h if h>0 else 1.0,0.25,4.0))
                d=float(np.nanmedian(g.y.to_numpy(float)[lo:hi]-g['median'].to_numpy(float)[lo:hi]))
            else: b,s,d=0.0,1.0,0.0
            out.append((*k,r0,b,s,d))
    cols=keys+['ref_i','b','s','d']
    B=pd.DataFrame(out,columns=cols)
    B['reference_date']=pd.to_datetime(B.ref_i,unit='D')
    return B

t0=time.time()
B56=est_b(56); print("b56",round(time.time()-t0),"s",len(B56))
B56h=est_b(56,by_h=True); print("b56 by h",round(time.time()-t0),"s")
B28=est_b(28); B14=est_b(14); print("windows done",round(time.time()-t0),"s")

df=df.merge(B56[['model','location','ref_i','b','s','d']],on=['model','location','ref_i'],how='left')
df=df.rename(columns={'b':'b56','s':'s56','d':'d56'})
df=df.merge(B56h[['model','location','horizon','ref_i','b']].rename(columns={'b':'bh'}),on=['model','location','horizon','ref_i'],how='left')
df=df.merge(B28[['model','location','ref_i','b']].rename(columns={'b':'b28'}),on=['model','location','ref_i'],how='left')
df=df.merge(B14[['model','location','ref_i','b']].rename(columns={'b':'b14'}),on=['model','location','ref_i'],how='left')
for c in ['b56','s56','d56','bh','b28','b14']: df[c]=df[c].fillna(0 if c!='s56' else 1)
df['s56']=df.s56.fillna(1.0)
df.to_pickle(P('out/rev_prep.pkl')); print("saved",df.shape)
