from paths import P, F
import pandas as pd, numpy as np, time
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
df=pd.read_pickle(P('out/rev_prep.pkl'))
df['b56']=df.b56.clip(-1.5,1.5); df['bh']=df.bh.clip(-1.5,1.5)
df['b14']=df.b14.clip(-1.5,1.5); df['b28']=df.b28.clip(-1.5,1.5)
df['s56']=df.s56.clip(0.5,3.0); df['d56']=df.d56.clip(-5000,5000)
ok=df[QC].max(axis=1)<=1e6
df=df[ok].reset_index(drop=True)
print("rows after quantile filter",len(df))

# phase 4
te=(df.target_end_date-df.event_date).dt.days
re=(df.reference_date-df.event_date).dt.days
df['ph4']=np.select(
  [df.phase.eq('turn'), (df.type.eq('peak'))&(te>0)&(te<=21)&(re>=-7), df.phase.eq('stable')],
  ['turn','post_peak','stable'], default='shoulder')
df.loc[df.ph4.eq('turn')&df.type.eq('trough'),'ph4']='turn_trough'
df.loc[df.ph4.eq('turn')&df.type.eq('peak'),'ph4']='turn_peak'
print(df.ph4.value_counts().to_string())

# ACI-style online scale
t0=time.time(); saci=[]
for (model,loc),g in df.groupby(['model','location'],sort=False):
    g=g.sort_values(['reference_date','horizon'])
    s=1.0
    for ref,gg in g.groupby('reference_date',sort=True):
        saci.append((model,loc,ref,s))
        h0=gg[gg.horizon==0]
        if len(h0):
            r0=h0.iloc[0]; m0=r0.med_log
            if r0['median']>0:
                l=np.expm1(m0+s*(np.log1p(r0.q025)-m0)); u=np.expm1(m0+s*(np.log1p(r0.q975)-m0))
                err=0.0 if (l<=r0.y<=u) else 1.0
                s=float(np.clip(s*np.exp(0.05*(err-0.05)),0.5,3.0))
S=pd.DataFrame(saci,columns=['model','location','reference_date','saci'])
df=df.merge(S,on=['model','location','reference_date'],how='left'); df['saci']=df.saci.fillna(1.0)
print("ACI",round(time.time()-t0),"s")

def met(Q,y,scale='count'):
    if scale=='log': Q=np.log1p(Q); y=np.log1p(y); m=Q[:,11]
    else: m=Q[:,11]
    w=np.zeros(len(Q)); un=np.zeros(len(Q)); ov=np.zeros(len(Q)); K=0
    for lo in LEV:
        if lo>=0.5: break
        hi=round(1-lo,4)
        if hi not in I: continue
        l=Q[:,I[lo]]; u=Q[:,I[hi]]; a=2*lo
        w+=(a/2)*(u-l); un+=np.where(y<l,l-y,0); ov+=np.where(y>u,y-u,0); K+=1
    den=K+0.5
    out={'wis':(0.5*np.abs(y-m)+w+un+ov)/den}
    for lvl in (0.5,0.9,0.95):
        lo=round((1-lvl)/2,4); hi=round(1-(1-lvl)/2,4)
        l=Q[:,I[lo]]; u=Q[:,I[hi]]
        out[f'cov{int(lvl*100)}']=((l<=y)&(y<=u)).astype(float); out[f'w{int(lvl*100)}']=u-l
    return out

Q0=df[QC].to_numpy(float); y=df.y.to_numpy(float); m0=df.med_log.to_numpy(float)
V={'orig':Q0,
   'logshift':np.expm1(np.log1p(Q0)+df.b56.to_numpy()[:,None]),
   'logshift_h':np.expm1(np.log1p(Q0)+df.bh.to_numpy()[:,None]),
   'logshift14':np.expm1(np.log1p(Q0)+df.b14.to_numpy()[:,None]),
   'logshift28':np.expm1(np.log1p(Q0)+df.b28.to_numpy()[:,None]),
   'addshift':np.clip(Q0+df.d56.to_numpy()[:,None],0,None),
   'logscale':np.where((df['median']>0).to_numpy()[:,None],np.expm1(m0[:,None]+df.s56.to_numpy()[:,None]*(np.log1p(Q0)-m0[:,None])),Q0),
   'logboth':np.where((df['median']>0).to_numpy()[:,None],np.expm1(m0[:,None]+df.b56.to_numpy()[:,None]+df.s56.to_numpy()[:,None]*(np.log1p(Q0)-m0[:,None])),np.expm1(np.log1p(Q0)+df.b56.to_numpy()[:,None])),
   'aci':np.where((df['median']>0).to_numpy()[:,None],np.expm1(m0[:,None]+df.saci.to_numpy()[:,None]*(np.log1p(Q0)-m0[:,None])),Q0)}
for k,Q in V.items():
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1); V[k]=Q
    r=met(Q,y); rl=met(Q,y,'log')
    for c,v in r.items(): df[f'{k}_{c}']=v
    df[f'{k}_wislog']=rl['wis']
    print(k,"count WIS",round(df[f'{k}_wis'].mean(),1),"turn-peak",round(df.loc[df.ph4=='turn_peak',f'{k}_wis'].mean(),1),
          "| log WIS",round(df[f'{k}_wislog'].mean(),4),"turn-peak",round(df.loc[df.ph4=='turn_peak',f'{k}_wislog'].mean(),4))
df.to_pickle(P('out/rev.pkl')); print("saved",df.shape)
