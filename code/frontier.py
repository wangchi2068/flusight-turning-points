import pandas as pd, numpy as np, json
LEV=np.array([0.01,0.025,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.975,0.99])
QC=[f"q{int(round(l*1000)):03d}" for l in LEV]; I={round(l,4):i for i,l in enumerate(LEV)}
d=pd.read_pickle('/workspace/study/out/recal.pkl')

def met(Q,y):
    m=Q[:,11]; w=np.zeros(len(Q)); un=np.zeros(len(Q)); ov=np.zeros(len(Q)); K=0
    for lo in LEV:
        if lo>=0.5: break
        hi=round(1-lo,4)
        if hi not in I: continue
        l=Q[:,I[lo]]; u=Q[:,I[hi]]; a=2*lo
        w+=(a/2)*(u-l); un+=np.where(y<l,l-y,0); ov+=np.where(y>u,y-u,0); K+=1
    den=K+0.5
    c95=((Q[:,I[0.025]]<=y)&(y<=Q[:,I[0.975]])).mean()
    return float(np.mean((0.5*np.abs(y-m)+w+un+ov)/den)), float(c95)

out={}
for label,sub in [("turn_peak",d[(d.model=='FluSight-ensemble')&(d.phase=='turn')&(d.type=='peak')]),
                  ("stable",d[(d.model=='FluSight-ensemble')&(d.phase=='stable')])]:
    Q0=sub[QC].to_numpy(float); y=sub.y.to_numpy(float)
    m0=np.log1p(sub['median'].to_numpy(float)); b=sub.b.to_numpy(float)
    rows=[]
    for lam in np.linspace(0.4,4.0,25):
        Q=np.expm1(m0[:,None]+b[:,None]+lam*(np.log1p(Q0)-m0[:,None]))
        Q=np.maximum.accumulate(np.clip(Q,0,None),axis=1)
        w,c=met(Q,y); rows.append((lam,w,c))
    out[label]=rows
    print(label,[(round(a,2),round(b_,1),round(c_,3)) for a,b_,c_ in rows][::4])

# lambda needed for cov95=0.95 and its WIS
for label,rows in out.items():
    arr=np.array(rows); idx=np.argmin(np.abs(arr[:,2]-0.95))
    print(label,"nearest95: lam",round(arr[idx,0],2),"cov",round(arr[idx,2],3),"WIS",round(arr[idx,1],1))
json.dump(out,open('/workspace/study/out/frontier.json','w'))
