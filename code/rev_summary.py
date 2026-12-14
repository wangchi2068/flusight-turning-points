from paths import P, F
import pandas as pd, numpy as np, json
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle(P('out/rev.pkl')); e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)].copy()
rng=np.random.default_rng(20261211)
def boot(g,c1,c2,B=2000):
    g=g.copy(); g['cl']=g.season.astype(str)+'_'+g.location
    cl=g.cl.unique(); idx={c:g.index[g.cl==c].to_numpy() for c in cl}
    dd=(g[c1]-g[c2]).to_numpy(); est=dd.mean(); draws=[]
    for _ in range(B):
        pick=rng.choice(cl,len(cl),replace=True)
        ii=np.concatenate([idx[c] for c in pick]); draws.append(dd[np.searchsorted(g.index.to_numpy(),ii)].mean() if False else (g.loc[ii,c1]-g.loc[ii,c2]).mean())
    return float(est),np.percentile(draws,[2.5,97.5]).tolist()
R={}
for ph in ['turn_peak','post_peak','turn_trough','stable']:
    g=e[e.ph4==ph]; R[ph]={'n':int(len(g))}
    for v in ['orig','logshift','addshift','logscale','logboth','aci','logshift14','logshift28','logshift_h']:
        R[ph][v]={'cov95':float(g[f'{v}_cov95'].mean()),'wis':float(g[f'{v}_wis'].mean()),
                  'w90':float(g[f'{v}_w90'].mean()),'lwis':float(g[f'{v}_wislog'].mean())}
    for v in ['logshift','addshift','aci']:
        R[ph][v+'_dWIS']=boot(g,f'{v}_wis','orig_wis')
        R[ph][v+'_dCOV']=boot(g,f'{v}_cov95','orig_cov95')
# per-model
p=[]
for m,g in d[(d.ph4=='turn_peak')&(d.location!='US')&(d.season<2026)].groupby('model'):
    if len(g)<200: continue
    p.append((m,len(g),g.orig_wis.mean(),g.logshift_wis.mean(),g.addshift_wis.mean(),
              g.orig_cov95.mean(),g.logshift_cov95.mean(),g.addshift_cov95.mean()))
p=pd.DataFrame(p,columns=['model','n','wis0','wis_ls','wis_add','cov0','cov_ls','cov_add'])
p['dWIS_ls']=100*(p.wis_ls-p.wis0)/p.wis0; p['dWIS_add']=100*(p.wis_add-p.wis0)/p.wis0
p['dCOV_ls']=p.cov_ls-p.cov0; p['dCOV_add']=p.cov_add-p.cov0
p.to_csv(P('out/rev_per_model.csv'),index=False)
R['per_model']={'n_models':int(len(p)),'ls_wis_better':int((p.dWIS_ls<0).sum()),'add_wis_better':int((p.dWIS_add<0).sum()),
 'ls_cov_better':int((p.dCOV_ls>0).sum()),'add_cov_better':int((p.dCOV_add>0).sum()),
 'ls_dWIS_med':float(p.dWIS_ls.median()),'add_dWIS_med':float(p.dWIS_add.median())}
# frontier on logshift (non-US)
tp=e[e.ph4=='turn_peak']; st=e[e.ph4=='stable']
def frontier(sub):
    Q0=sub[QC].to_numpy(float); y=sub.y.to_numpy(float); m0=sub.med_log.to_numpy(float); b=sub.b56.to_numpy(float)
    rows=[]
    for lam in np.linspace(0.4,4.0,25):
        Q=np.expm1(m0[:,None]+b[:,None]+lam*(np.log1p(Q0)-m0[:,None])); Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1)
        m=Q[:,11];w=np.zeros(len(Q));un=np.zeros(len(Q));ov=np.zeros(len(Q));K=0
        for lo in LEV:
            if lo>=0.5:break
            hi=round(1-lo,4)
            if hi not in I:continue
            l=Q[:,I[lo]];u=Q[:,I[hi]];a=2*lo
            w+=(a/2)*(u-l);un+=np.where(y<l,l-y,0);ov+=np.where(y>u,y-u,0);K+=1
        den=K+0.5; wis=float(np.mean((0.5*np.abs(y-m)+w+un+ov)/den))
        cov=float(np.mean((Q[:,I[0.025]]<=y)&(y<=Q[:,I[0.975]])))
        rows.append((float(lam),wis,cov))
    return rows
R['frontier']={'turn_peak':frontier(tp),'stable':frontier(st)}
json.dump(R,open(P('out/rev_summary.json'),'w'),indent=1)
print(json.dumps({k:{kk:(vv if not isinstance(vv,dict) else {k2:round(v2,3) for k2,v2 in vv.items()}) for kk,vv in R[k].items()} for k in ['turn_peak','post_peak']},indent=1)[:1800])
