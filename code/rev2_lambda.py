import pandas as pd, numpy as np
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle('/workspace/study/out/rev.pkl')
e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)]
Q0=e[QC].to_numpy(float); Y=e.y.to_numpy(float); m=e['median'].to_numpy(float); b=e.b56.to_numpy(float)
def logcomp(Q,y):
    Q=np.maximum.accumulate(np.clip(Q,0,1e6),axis=1); L=np.log1p(Q); yl=np.log1p(y); mm=L[:,11]
    w=pb=pa=0.0;K=0
    for lo in LEV:
        if lo>=0.5:break
        hi=round(1-lo,4)
        if hi not in I:continue
        l=L[:,I[lo]];u=L[:,I[hi]];a=2*lo
        w+=(a/2)*(u-l).mean();pb+=np.where(yl<l,l-yl,0).mean();pa+=np.where(yl>u,yl-u,0).mean();K+=1
    den=K+0.5
    return dict(med=float((0.5*np.abs(yl-mm)).mean()/den),width=float(w/den),below=float(pb/den),above=float(pa/den))
rows=[]
for ph in ['turn_peak','post_peak']:
    msk=(e.ph4==ph).to_numpy(); Q=Q0[msk]; y=Y[msk]; mm=m[msk]; bb=b[msk]
    for lab,QQ in [('orig',Q),('logshift',np.expm1(np.log1p(Q)+bb[:,None]))]:
        c=logcomp(QQ,y); c.update(phase=ph,variant=lab,lwis=float(sum(c.values())),
            cov=float(np.mean((QQ[:,I[0.025]]<=y)&(y<=QQ[:,I[0.975]]))),
            w90=float(np.mean(QQ[:,I[0.95]]-QQ[:,I[0.05]])),
            wlog90=float(np.mean(np.log1p(QQ[:,I[0.95]])-np.log1p(QQ[:,I[0.05]]))))
        rows.append(c)
    for lam in [0.6,0.8,1.0,1.2,1.4,1.6]:
        QQ=np.expm1(np.log1p(mm)[:,None]+bb[:,None]+lam*(np.log1p(Q)-np.log1p(mm)[:,None]))
        QQ=np.maximum.accumulate(np.clip(QQ,0,1e6),axis=1); L=np.log1p(QQ); yl=np.log1p(y)
        w=pb=pa=0.0;K=0
        for lo in LEV:
            if lo>=0.5:break
            hi=round(1-lo,4)
            if hi not in I:continue
            l=L[:,I[lo]];u=L[:,I[hi]];a=2*lo
            w+=(a/2)*(u-l).mean();pb+=np.where(yl<l,l-yl,0).mean();pa+=np.where(yl>u,yl-u,0).mean();K+=1
        lw=dict(med=float((0.5*np.abs(yl-L[:,11])).mean()/(K+0.5)),width=float(w/(K+0.5)),below=float(pb/(K+0.5)),above=float(pa/(K+0.5)))
        lw['lwis']=float(sum(lw.values()))
        lw['cov']=float(np.mean((QQ[:,I[0.025]]<=y)&(y<=QQ[:,I[0.975]])))
        lw['w90']=float(np.mean(QQ[:,I[0.95]]-QQ[:,I[0.05]]))
        lw['wlog90']=float(np.mean(np.log1p(QQ[:,I[0.95]])-np.log1p(QQ[:,I[0.05]])))
        lw.update(phase=ph,variant=f'lam{lam}',lam=lam); rows.append(lw)
S=pd.DataFrame(rows); S.to_csv('/workspace/study/out/rev2_lambda.csv',index=False)
print(S.round(4).to_string(index=False))
