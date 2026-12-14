import pandas as pd, numpy as np, json
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle('/workspace/study/out/rev.pkl')
e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)].copy().reset_index(drop=True)

def wis_vec(Q,y):
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1)
    mm=Q[:,11]; w=np.zeros(len(Q));pb=np.zeros(len(Q));pa=np.zeros(len(Q));K=0
    for lo in LEV:
        if lo>=0.5:break
        hi=round(1-lo,4)
        if hi not in I:continue
        l=Q[:,I[lo]];u=Q[:,I[hi]];a=2*lo
        w+=(a/2)*(u-l);pb+=np.where(y<l,l-y,0);pa+=np.where(y>u,y-u,0);K+=1
    den=K+0.5
    return (0.5*np.abs(y-mm)+w+pb+pa)/den, ((Q[:,I[0.025]]<=y)&(y<=Q[:,I[0.975]])).astype(float)

def aci_scale(sub,gamma=0.05,mode='horizon'):
    sub=sub.copy(); sub['_i']=np.arange(len(sub))
    sub=sub.sort_values(['location','target_end_date','horizon']).reset_index(drop=True)
    Q=sub[QC].to_numpy(float); y=sub.y.to_numpy(float); med=sub['median'].to_numpy(float)
    S=np.ones(len(Q))
    for lc,g in sub.groupby('location',sort=False):
        s=np.ones(4); sc=1.0
        for dt,gg in g.groupby('target_end_date',sort=True):
            gi=gg.index.to_numpy(); hs=gg.horizon.to_numpy(int); er={}
            for j,hh in zip(gi,hs):
                sj=s[hh] if mode=='horizon' else sc
                S[j]=sj
                l=med[j]+sj*(Q[j,I[0.025]]-med[j]); u=med[j]+sj*(Q[j,I[0.975]]-med[j])
                er[hh]=0.0 if (l<=y[j]<=u) else 1.0
            if mode=='horizon':
                for hh in er: s[hh]*=np.exp(gamma*(er[hh]-0.05))
            elif 0 in er: sc*=np.exp(gamma*(er[0]-0.05))
    Qa=med[:,None]+S[:,None]*(Q-med[:,None])
    out=np.empty_like(Qa); out[sub['_i'].to_numpy()]=Qa
    return out

def boot(df,c1,c2,label):
    rng=np.random.default_rng(11)
    g=df.copy(); g['cl']=g.season.astype(str)+'_'+g.location
    cl=g.cl.unique(); pos=np.arange(len(g))
    idx={c:pos[(g.cl==c).to_numpy()] for c in cl}
    out={'label':label,'point':{c1:float(df[c1].mean()),c2:float(df[c2].mean())}}
    for col in [c1,c2]:
        v=df[col].to_numpy(); B=[]
        for _ in range(2000):
            pick=rng.choice(cl,len(cl),replace=True)
            ii=np.concatenate([idx[c] for c in pick]); B.append(v[ii].mean())
        out[col]=[float(np.percentile(B,2.5)),float(np.percentile(B,97.5))]
    return out
R={}
Q0=e[QC].to_numpy(float); Y=e.y.to_numpy(float); m=e['median'].to_numpy(float); b=e.b56.to_numpy(float); dl=e.d56.to_numpy(float)
w0,c0=wis_vec(Q0,Y); e['d_wis_orig']=w0; e['d_cov_orig']=c0
arms={'add_hist':np.clip(Q0+dl[:,None],0,None),
      'mult_amp':np.clip(Q0+((np.exp(b)-1)*(1+m))[:,None],0,None),
      'logshift':np.expm1(np.log1p(Q0)+b[:,None])}
for k,Q in arms.items():
    w,c=wis_vec(Q,Y); e[k+'_diff']=w-w0; e[k+'_cdiff']=c-c0
for ph in ['turn_peak','post_peak','stable']:
    s=e[e.ph4==ph]
    for k in arms:
        R[f'{ph}_{k}']=boot(s,k+'_diff',k+'_cdiff',k)
# ACI recompute
e['aci_Q']=pd.Series([np.nan]*len(e))
for ph in ['turn_peak','post_peak','stable']:
    msk=(e.ph4==ph).to_numpy()
    Qa=aci_scale(e[msk],0.05,'horizon')
    w,c=wis_vec(Qa,Y[msk])
    e.loc[msk,'aci_diff']=w-w0[msk]; e.loc[msk,'aci_cdiff']=c-c0[msk]
    R[f'{ph}_aci']=boot(e[msk],'aci_diff','aci_cdiff','aci')
json.dump(R,open('/workspace/study/out/rev3_boot.json','w'),ensure_ascii=False,indent=1)
for k,v in R.items(): print(k,v['point'],v['aci_diff'] if 'aci_diff' in v else '',v.get('add_hist_diff',''))
