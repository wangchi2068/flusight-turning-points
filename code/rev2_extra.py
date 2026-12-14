import pandas as pd, numpy as np, json
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle('/workspace/study/out/rev.pkl')
e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)].copy()
Q0=e[QC].to_numpy(float); Y=e.y.to_numpy(float); m=e['median'].to_numpy(float)
b=e.b56.to_numpy(float); dl=e.d56.to_numpy(float)
R={}

def met(Q,y):
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1)
    mm=Q[:,11]; w=np.zeros(len(Q));pb=np.zeros(len(Q));pa=np.zeros(len(Q));K=0
    for lo in LEV:
        if lo>=0.5:break
        hi=round(1-lo,4)
        if hi not in I:continue
        l=Q[:,I[lo]];u=Q[:,I[hi]];a=2*lo
        w+=(a/2)*(u-l);pb+=np.where(y<l,l-y,0);pa+=np.where(y>u,y-u,0);K+=1
    den=K+0.5
    tot=(0.5*np.abs(y-mm)+w+pb+pa)/den
    return dict(wis=tot.mean(),width=w.mean()/den,below=pb.mean()/den,above=pa.mean()/den,med=(0.5*np.abs(y-mm)).mean()/den,
                cov=float(np.mean((Q[:,I[0.025]]<=y)&(y<=Q[:,I[0.975]]))),
                pabove=float(np.mean(y>Q[:,I[0.975]])),pbelow=float(np.mean(y<Q[:,I[0.025]])),
                w90=float(np.mean(Q[:,I[0.95]]-Q[:,I[0.05]])),
                wlog90=float(np.mean(np.log1p(Q[:,I[0.95]])-np.log1p(Q[:,I[0.05]]))))

def lwis(Q,y):
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1); QL=np.log1p(Q); yl=np.log1p(y); mm=QL[:,11]
    w=np.zeros(len(Q));pb=np.zeros(len(Q));pa=np.zeros(len(Q));K=0
    for lo in LEV:
        if lo>=0.5:break
        hi=round(1-lo,4)
        if hi not in I:continue
        l=QL[:,I[lo]];u=QL[:,I[hi]];a=2*lo
        w+=(a/2)*(u-l);pb+=np.where(yl<l,l-yl,0);pa+=np.where(yl>u,yl-u,0);K+=1
    return float(np.mean((0.5*np.abs(yl-mm)+w+pb+pa)/(K+0.5)))

V={'orig':Q0,'add_hist':np.clip(Q0+dl[:,None],0,None),
   'mult_amp':np.clip(Q0+((np.exp(b)-1)*(1+m))[:,None],0,None),
   'logshift':np.expm1(np.log1p(Q0)+b[:,None])}
tab=[]
for ph in ['turn_peak','post_peak','stable','shoulder']:
    mask=(e.ph4==ph).to_numpy()
    for k,Q in V.items():
        r=met(Q[mask],Y[mask]); r.update(phase=ph,variant=k,n=int(mask.sum()),lwis=lwis(Q[mask],Y[mask]))
        tab.append(r)
T=pd.DataFrame(tab); T.to_csv('/workspace/study/out/rev2_decomp.csv',index=False)
print(T.round(3).to_string())

# displacement magnitudes
tp=(e.ph4=='turn_peak').to_numpy(); pp=(e.ph4=='post_peak').to_numpy()
for nm,msk in [('turn_peak',tp),('post_peak',pp)]:
    R[nm+'_disp']={'d56_med':float(np.median(dl[msk])),'d56_sd':float(np.std(dl[msk])),
        'mult_amp_med':float(np.median(((np.exp(b)-1)*(1+m))[msk])),
        'expb_med':float(np.median(np.exp(b[msk]))),'b56_med':float(np.median(b[msk]))}
print(json.dumps(R,ensure_ascii=False,indent=1))

# ---- horizon-matched ACI, gamma grid ----
def aci_run(sub,gamma,mode='horizon'):
    sub=sub.sort_values(['location','target_end_date']).reset_index(drop=True)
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
    Qa=np.maximum.accumulate(np.clip(Qa,0,1e6),axis=1)
    return met(Qa,y)

rows=[]
for mode in ['horizon','h0']:
    for g in [0.05,0.15,0.30]:
        for ph in ['turn_peak','post_peak','stable']:
            msk=(e.ph4==ph).to_numpy()
            sub=e[msk]
            r=aci_run(sub,g,mode); r.update(mode=mode,gamma=g,phase=ph,n=len(sub))
            rows.append(r)
A=pd.DataFrame(rows); A.to_csv('/workspace/study/out/rev2_aci.csv',index=False)
print(A[['mode','gamma','phase','n','cov','wis','width','pabove','pbelow']].round(3).to_string())
R['aci']=A[['mode','gamma','phase','n','cov','wis','width']].round(4).to_dict('records')

# ---- 14d mechanism ----
diag={}
for nm,msk in [('turn_peak',tp),('post_peak',pp)]:
    q=lambda x:[float(np.quantile(x,p)) for p in [.05,.25,.5,.75,.95]]
    diag[nm]={'b14_q':q(e.b14[msk]),'b56_q':q(e.b56[msk]),'bh_q':q(e.bh[msk]),
              'b14_sd':float(np.std(e.b14[msk])),'b56_sd':float(np.std(e.b56[msk])),
              'corr_b14_b56':float(np.corrcoef(e.b14[msk],e.b56[msk])[0,1])}
    # WIS harm vs b, post-peak
print(json.dumps(diag,indent=1)); R['diag14']=diag
# post-peak: WIS of logshift14 and logshift by b56 quintile
pp_rows=e[pp].copy()
pp_rows['bq']=pd.qcut(pp_rows.b56.rank(method='first'),5,labels=False)
g=pp_rows.groupby('bq').agg(b56=('b56','median'),b14=('b14','median'),n=('y','size'),
   wis_56=('logshift_wis','mean'),wis_14=('logshift14_wis','mean'),cov_56=('logshift_cov95','mean'),cov_14=('logshift14_cov95','mean'))
print(g.round(3).to_string()); g.to_csv('/workspace/study/out/rev2_bq.csv'); R['bq']=g.round(4).reset_index().to_dict('records')

# ---- growth at origin ----
truth=pd.read_csv('/workspace/study/hub/target-data/target-hospital-admissions.csv')
truth['date']=pd.to_datetime(truth['date']); truth['location']=truth['location'].astype(str)
truth=truth[['date','location','value']].drop_duplicates(['date','location']).sort_values(['location','date'])
truth['l']=np.log1p(truth.value)
truth['g0']=truth.groupby('location')['l'].diff()
truth['gprev']=truth.groupby('location')['l'].diff().shift(1)
e2=e.merge(truth[['date','location','g0']].rename(columns={'date':'reference_date'}),on=['location','reference_date'],how='left')
def gb(x):
    return pd.cut(x,[-9,-.15,-.05,.05,.15,9],labels=['<-0.15','-0.15~-0.05','-0.05~0.05','0.05~0.15','>0.15'])
e2['gbin']=gb(e2.g0)
gr=e2.groupby(['ph4','gbin'],observed=True).agg(n=('y','size'),cov=('orig_cov95','mean'),wis=('orig_wis','mean'),pabove=('y','size'))
# recompute pabove via quantiles
for ph in ['turn_peak','post_peak']:
    s=e2[e2.ph4==ph]
    for bname,col in [('g0','gbin')]:
        t=s.groupby(col,observed=True).apply(lambda x: pd.Series({'n':len(x),
            'cov':np.mean((x.q025<=x.y)&(x.y<=x.q975)),
            'pabove':np.mean(x.y>x.q975),'pbelow':np.mean(x.y<x.q025),
            'wis':x.orig_wis.mean()}),include_groups=False)
        print(ph,bname); print(t.round(3).to_string())
        t.to_csv(f'/workspace/study/out/rev2_growth_{ph}.csv')
        R[f'growth_{ph}']=t.round(4).reset_index().to_dict('records')

# ---- season table, exclude 2026 ----
main=e2[e2.season<2026]
st=main.groupby(['season','ph4']).apply(lambda x: pd.Series({'n':len(x),
    'cov':np.mean((x.q025<=x.y)&(x.y<=x.q975)),'wis':x.orig_wis.mean(),
    'wis_logshift':x.logshift_wis.mean(),'cov_logshift':x.logshift_cov95.mean()}),include_groups=False)
print(st.round(3).to_string()); st.to_csv('/workspace/study/out/rev2_season.csv'); R['season']=st.round(4).reset_index().to_dict('records')

# ---- per horizon at turn_peak ----
ph=e2[e2.ph4=='turn_peak']
hr=ph.groupby('horizon').apply(lambda x: pd.Series({'n':len(x),
    'cov':np.mean((x.q025<=x.y)&(x.y<=x.q975)),
    'pabove':np.mean(x.y>x.q975),'pbelow':np.mean(x.y<x.q025),
    'wis':x.orig_wis.mean(),'w90':x.orig_w90.mean(),
    'cov_corr':x.logshift_cov95.mean(),'wis_corr':x.logshift_wis.mean(),
    'b56':x.b56.median()}),include_groups=False)
print(hr.round(3).to_string()); hr.to_csv('/workspace/study/out/rev2_horizon.csv'); R['horizon']=hr.round(4).reset_index().to_dict('records')

# ---- counts ----
R['counts']={'nonus':int(len(e)),'nonus_main_2023_2025':int(len(main)),
 'us':int(len(d[d.location=='US'])),'season2026_nonus':int((e.season==2026).sum())}
print(json.dumps(R['counts'],indent=1))
json.dump(R,open('/workspace/study/out/rev2_extra.json','w'),ensure_ascii=False,indent=1)
