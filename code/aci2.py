import pandas as pd, numpy as np
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle('/workspace/study/out/rev.pkl')
e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)].copy()
def wis_vec(Q,y):
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1); mm=Q[:,11]
    w=np.zeros(len(Q));pb=np.zeros(len(Q));pa=np.zeros(len(Q));K=0
    for lo in LEV:
        if lo>=0.5:break
        hi=round(1-lo,4)
        if hi not in I:continue
        l=Q[:,I[lo]];u=Q[:,I[hi]];a=2*lo
        w+=(a/2)*(u-l);pb+=np.where(y<l,l-y,0);pa+=np.where(y>u,y-u,0);K+=1
    return (0.5*np.abs(y-mm)+w+pb+pa)/(K+0.5), ((Q[:,I[0.025]]<=y)&(y<=Q[:,I[0.975]])).astype(float)
rows=[]
for ph in ['turn_peak','post_peak','turn_trough','stable','shoulder']:
    sub=e[e.ph4==ph].copy(); pw=sub.index.to_numpy()
    sub['_i']=np.arange(len(sub)); sub=sub.sort_values(['location','target_end_date','horizon']).reset_index(drop=True)
    Q=sub[QC].to_numpy(float); y=sub.y.to_numpy(float); med=sub['median'].to_numpy(float); S=np.ones(len(Q))
    for lc,g in sub.groupby('location',sort=False):
        s=np.ones(4)
        for dt,gg in g.groupby('target_end_date',sort=True):
            gi=gg.index.to_numpy(); hs=gg.horizon.to_numpy(int); er={}
            for j,hh in zip(gi,hs):
                S[j]=s[hh]
                l=med[j]+S[j]*(Q[j,I[0.025]]-med[j]); u=med[j]+S[j]*(Q[j,I[0.975]]-med[j])
                er[hh]=0.0 if (l<=y[j]<=u) else 1.0
            for hh in er: s[hh]*=np.exp(0.05*(er[hh]-0.05))
    Qa=np.maximum.accumulate(np.clip(med[:,None]+S[:,None]*(Q-med[:,None]),0,1e6),axis=1)
    w,c=wis_vec(Qa,y)
    out=np.empty(len(Q)); out[sub['_i'].to_numpy()]=w
    outc=np.empty(len(Q)); outc[sub['_i'].to_numpy()]=c
    rows.append(pd.DataFrame({'idx':pw,'aci2_wis':out,'aci2_cov95':outc}))
pd.concat(rows).to_csv('/workspace/study/out/aci2.csv',index=False)
print('aci2 done',sum(len(r) for r in rows))
