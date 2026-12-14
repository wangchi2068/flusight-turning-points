import pandas as pd, numpy as np, time
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]
I={round(l,4):i for i,l in enumerate(LEV)}

df=pd.read_pickle('/workspace/study/out/scored.pkl')
df=df.reset_index(drop=True)
df['med_log']=np.log1p(df['median'].to_numpy(float))
df['r']=np.log1p(df['y'].to_numpy(float))-df['med_log']

# ---- estimate rolling bias/scale from own past residuals (no leakage) ----
t0=time.time(); bs=[]
for (model,loc),g in df.groupby(['model','location'],sort=False):
    g=g.sort_values('target_end_date')
    tgt=g.target_end_date.values.astype('datetime64[D]').astype(np.int64)
    rr=g.r.to_numpy(float); hw=g.hw50_log.to_numpy(float)
    refs=g.reference_date.values.astype('datetime64[D]').astype(np.int64)
    for r0 in np.unique(refs):
        lo=np.searchsorted(tgt,r0-56,'left'); hi=np.searchsorted(tgt,r0,'left')
        if hi-lo>=6:
            b=np.nanmedian(rr[lo:hi]); h=np.nanmedian(hw[lo:hi])
            s=np.nanmedian(np.abs(rr[lo:hi]))/h if h and np.isfinite(h) and h>0 else 1.0
            s=float(np.clip(s,0.25,4.0))
            if not np.isfinite(b): b=0.0
        else:
            b=0.0; s=1.0
        bs.append((model,loc,r0,b,s))
B=pd.DataFrame(bs,columns=['model','location','ref_i','b','s'])
B['reference_date']=pd.to_datetime(B.ref_i,unit='D')
df['ref_i']=df.reference_date.values.astype('datetime64[D]').astype(np.int64)
df=df.merge(B[['model','location','ref_i','b','s']],on=['model','location','ref_i'],how='left')
df['b']=df.b.fillna(0.0); df['s']=df.s.fillna(1.0)
print("bias/scale estimated",round(time.time()-t0),"s | corr(b,rising)=",np.corrcoef(df.b,df.y-df['median'])[0,1].round(3))

def metrics(Q,y):
    m=Q[:,11]; width=np.zeros(len(Q)); pb=np.zeros(len(Q)); pa=np.zeros(len(Q)); K=0
    for lo in LEV:
        if lo>=0.5: break
        hi=round(1-lo,4)
        if hi not in I: continue
        l=Q[:,I[lo]]; u=Q[:,I[hi]]; a=2*lo
        width+=(a/2)*(u-l)
        pb+=np.where(y<l,l-y,0.0); pa+=np.where(y>u,y-u,0.0); K+=1
    den=K+0.5
    out={'wis':(0.5*np.abs(y-m)+width+pb+pa)/den,
         'wis_width':width/den,'wis_pen_below':pb/den,'wis_pen_above':pa/den}
    for lvl in (0.5,0.8,0.9,0.95):
        lo=round((1-lvl)/2,4); hi=round(1-(1-lvl)/2,4)
        l=Q[:,I[lo]]; u=Q[:,I[hi]]
        out[f'cov{int(lvl*100)}']=((l<=y)&(y<=u)).astype(float)
        out[f'width{int(lvl*100)}']=u-l
    return out

Q0=df[QC].to_numpy(float)
y=df.y.to_numpy(float); m0=df.med_log.to_numpy(float); b=df.b.to_numpy(float); s=df.s.to_numpy(float)
variants={'orig':Q0,
 'center':np.expm1(np.log1p(Q0)+b[:,None]),
 'scale':np.expm1(m0[:,None]+s[:,None]*(np.log1p(Q0)-m0[:,None])),
 'both':np.expm1(m0[:,None]+b[:,None]+s[:,None]*(np.log1p(Q0)-m0[:,None]))}
for k in variants:
    Q=np.clip(variants[k],0,None); Q=np.maximum.accumulate(Q,axis=1); variants[k]=Q

for name,Q in variants.items():
    t=time.time(); res=metrics(Q,y)
    for c,v in res.items(): df[f'{name}_{c}']=v
    print(name,round(time.time()-t,1),"s")
df.to_pickle('/workspace/study/out/recal.pkl')
print("saved",df.shape)
