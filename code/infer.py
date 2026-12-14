import pandas as pd, numpy as np, json
d=pd.read_pickle('/workspace/study/out/recal.pkl')
rng=np.random.default_rng(20261211)

def boot(sub, cols, B=2000):
    """cluster bootstrap by (season, location) for mean differences"""
    sub=sub.copy(); sub['cl']=sub.season.astype(str)+"_"+sub.location
    cl=sub.cl.unique(); idx={c:sub.index[sub.cl==c].to_numpy() for c in cl}
    est=sub[cols].mean()
    draws=[]
    for _ in range(B):
        pick=rng.choice(cl,size=len(cl),replace=True)
        ii=np.concatenate([idx[c] for c in pick])
        draws.append(sub.loc[ii,cols].mean().to_numpy())
    draws=np.array(draws)
    return est, np.percentile(draws,[2.5,97.5],axis=0)

def block(name,sub):
    sub=sub.copy()
    sub['dWIS']=sub.center_wis-sub.orig_wis
    sub['dCOV']=sub.center_cov95-sub.orig_cov95
    est,ci=boot(sub,['dWIS','dCOV'])
    print(f"{name:24s} n={len(sub):6d}  dWIS={est.dWIS:8.1f} [{ci[0,0]:7.1f},{ci[1,0]:6.1f}]  dCOV95={est.dCOV:+.3f} [{ci[0,1]:+.3f},{ci[1,1]:+.3f}]")
    return dict(n=int(len(sub)),dWIS=float(est.dWIS),dWIS_lo=float(ci[0,0]),dWIS_hi=float(ci[1,0]),
                dCOV=float(est.dCOV),dCOV_lo=float(ci[0,1]),dCOV_hi=float(ci[1,1]))

e=d[d.model=='FluSight-ensemble']
R={}
print("=== ensemble: center vs orig ===")
R['turn_peak']=block("turn peak",e[(e.phase=='turn')&(e.type=='peak')])
R['turn_trough']=block("turn trough",e[(e.phase=='turn')&(e.type=='trough')])
R['stable']=block("stable",e[e.phase=='stable'])
R['all']=block("all phases",e)

print("\n=== ensemble mean levels by phase (center vs orig) ===")
for ph,s in e.groupby('phase'):
    print(ph, "WIS",round(s.orig_wis.mean(),1),"->",round(s.center_wis.mean(),1),
          "| cov95",round(s.orig_cov95.mean(),3),"->",round(s.center_cov95.mean(),3),
          "| width90",round(s.orig_width90.mean(),0),"->",round(s.center_width90.mean(),0))

print("\n=== per-model effect at turn peaks ===")
rows=[]
for m,g in d[(d.phase=='turn')&(d.type=='peak')].groupby('model'):
    if len(g)<200: continue
    rows.append((m,len(g),g.orig_wis.mean(),g.center_wis.mean(),g.orig_cov95.mean(),g.center_cov95.mean()))
p=pd.DataFrame(rows,columns=['model','n','wis0','wis1','cov0','cov1'])
p['dWISpct']=100*(p.wis1-p.wis0)/p.wis0; p['dCOV']=p.cov1-p.cov0
print("models:",len(p),"| WIS improved:",int((p.dWISpct<0).sum()),"| COV improved:",int((p.dCOV>0).sum()))
print(p[['dWISpct','dCOV']].describe().round(3).to_string())
p.to_csv('/workspace/study/out/per_model.csv',index=False)
json.dump(R,open('/workspace/study/out/infer.json','w'),indent=1)
print("\naggregate effect of phase-blind recentering: WIS",round(e.orig_wis.mean(),1),"->",round(e.center_wis.mean(),1))
