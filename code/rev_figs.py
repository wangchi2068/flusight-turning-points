import pandas as pd, numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for c in ["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei"]:
    if c in [f.name for f in fm.fontManager.ttflist]: plt.rcParams["font.family"]=c; break
plt.rcParams["axes.unicode_minus"]=False
NAVY="#1E3A5F"; RUST="#C85A32"; GREEN="#2E6F5E"; GREY="#64748B"; GOLD="#B08968"

d=pd.read_pickle('out/rev.pkl')
a2=pd.read_csv('out/aci2.csv').set_index('idx'); d=d.join(a2)
e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)]
R=json.load(open('out/rev_summary.json'))
B3=json.load(open('out/rev3_boot.json'))

# ---------- Fig 2 ----------
fig,ax=plt.subplots(1,2,figsize=(12.6,4.4),gridspec_kw={'width_ratios':[1.35,1]})
phs=['turn_peak','post_peak','turn_trough','stable']; pl=['峰前转折','峰后反转','谷底转折','稳定期']
V=[('orig','原始',GREY),('addshift','等宽平移',GOLD),('logshift','对数位置',NAVY),('aci2','在线尺度(ACI)',GREEN)]
x=np.arange(4); w=.2
for k,(v,lab,c) in enumerate(V):
    vals=[e[e.ph4==p][f'{v}_cov95'].mean() for p in phs]
    ax[0].bar(x+(k-1.5)*w,vals,w,color=c,label=lab)
ax[0].axhline(.95,color='#0F172A',ls='--',lw=1); ax[0].text(0.02,.962,'名义 95%',fontsize=8,color='#0F172A')
ax[0].set_xticks(x); ax[0].set_xticklabels(pl); ax[0].set_ylim(0,1.04)
ax[0].set_ylabel("95% 区间经验覆盖率")
ax[0].legend(frameon=False,fontsize=8,ncol=4,loc='upper center',bbox_to_anchor=(0.5,-0.13))
ax[0].set_title("A  四种处理的分阶段覆盖率(非 US)",loc='left',fontsize=11,color=NAVY)
for s in ['top','right']: ax[0].spines[s].set_visible(False)

rows=[]; 
for p,plab in [('turn_peak','峰前'),('post_peak','峰后')]:
    for v,lab,c in [('addshift','等宽平移',GOLD),('logshift','对数位置',NAVY),('aci2','ACI',GREEN)]:
        if v=='aci2':
            est=B3[p+'_aci']['point']['aci_diff']; ci=B3[p+'_aci']['aci_diff']
        else:
            est,ci=R[p][v+'_dWIS']
        base=e[e.ph4==p].orig_wis.mean()
        rows.append((f"{plab} · {lab}",100*est/base,100*ci[0]/base,100*ci[1]/base,c))
rows=rows[::-1]; y=np.arange(len(rows))
for i,(lab,v,lo,hi,c) in enumerate(rows):
    ax[1].plot([lo,hi],[i,i],color=c,lw=1.6); ax[1].scatter([v],[i],color=c,s=40,zorder=4)
ax[1].axvline(0,color='#0F172A',lw=1)
ax[1].set_yticks(y); ax[1].set_yticklabels([r[0] for r in rows],fontsize=8.5)
ax[1].set_xlabel("相对原始预测的 WIS 变化(%)")
ax[1].set_title("B  配对差与聚类自助法区间",loc='left',fontsize=11,color=NAVY)
for s in ['top','right']: ax[1].spines[s].set_visible(False)
ax[1].grid(axis='x',color="#E2E8F0",lw=.7); ax[1].set_axisbelow(True)
fig.suptitle("峰前靠位置,峰后靠自适应:两种校正各自失灵的地方",fontsize=12.5,x=0.01,ha='left',y=1.0)
fig.tight_layout(rect=[0,0,1,.95]); fig.savefig('/workspace/out/fig2-recal.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 3 ----------
fr=R['frontier']; fig,ax=plt.subplots(figsize=(6.6,4.5))
for lab,c,mk in [('turn_peak',NAVY,'o'),('stable',GREEN,'s')]:
    a=np.array(fr[lab]); ax.plot(a[:,2],a[:,1],color=c,lw=1.8,marker=mk,ms=3.5,label='峰前转折' if lab=='turn_peak' else '稳定期')
    i=np.argmin(np.abs(a[:,0]-1.0)); ax.scatter(a[i,2],a[i,1],s=90,facecolor='white',edgecolor=c,lw=1.8,zorder=5)
    ax.annotate('λ=1',(a[i,2],a[i,1]),textcoords='offset points',xytext=(-32,-16) if lab=='turn_peak' else (-30,10),fontsize=8.5,color=c)
    j=np.argmin(np.abs(a[:,2]-0.95)); ax.scatter(a[j,2],a[j,1],marker='*',s=140,color=GOLD,zorder=6)
    ax.annotate(f'λ={a[j,0]:.2f}',(a[j,2],a[j,1]),textcoords='offset points',xytext=(12,2) if lab=='turn_peak' else (10,-14),fontsize=8,color=GOLD)
tp=R['turn_peak']
ax.scatter(tp['orig']['cov95'],tp['orig']['wis'],s=60,color=RUST,zorder=5); ax.annotate('原始',(tp['orig']['cov95'],tp['orig']['wis']),textcoords='offset points',xytext=(6,-13),fontsize=8.5,color=RUST)
ax.scatter(tp['aci']['cov95'],tp['aci']['wis'],s=80,marker='D',color=GREEN,zorder=5); ax.annotate('ACI',(tp['aci']['cov95'],tp['aci']['wis']),textcoords='offset points',xytext=(8,4),fontsize=8.5,color=GREEN)
ax.scatter(tp['addshift']['cov95'],tp['addshift']['wis'],s=80,marker='P',color=GOLD,zorder=5); ax.annotate('等宽平移',(tp['addshift']['cov95'],tp['addshift']['wis']),textcoords='offset points',xytext=(8,-12),fontsize=8.5,color=GOLD)
ax.axvline(.95,color='#0F172A',ls='--',lw=.9); ax.text(.952,ax.get_ylim()[1]*.98,'0.95',fontsize=8,va='top')
ax.text(.02,.03,'曲线:对数位置平移叠加宽度因子 λ',transform=ax.transAxes,fontsize=7.5,color=GREY)
ax.set_xlabel("95% 区间经验覆盖率"); ax.set_ylabel("平均 WIS(非 US)")
ax.set_title("前沿与三个替代方案的位置",loc='left',fontsize=11,color=NAVY)
ax.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(0.5,-0.15),ncol=2)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(color="#E2E8F0",lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('/workspace/out/fig4-frontier.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 4 ----------
p=pd.read_csv('out/rev_per_model.csv'); fig,ax=plt.subplots(figsize=(6.6,4.4))
ax.scatter(100*p.dCOV_ls,p.dWIS_ls,s=np.clip(p.n/6,12,110),color=NAVY,alpha=.45,edgecolor='white',lw=.7,label='对数位置校正')
ax.scatter(100*p.dCOV_add,p.dWIS_add,s=np.clip(p.n/6,12,110),color=GOLD,alpha=.45,edgecolor='white',lw=.7,label='等宽平移')
ax.axhline(0,color='#0F172A',lw=1); ax.axvline(0,color='#0F172A',lw=1)
ax.set_xlabel("Δ 覆盖率(百分点)"); ax.set_ylabel("Δ WIS(%)")
ax.set_ylim(-60,80)
ax.set_title(f"{len(p)} 个模型:两种校正的 WIS 与覆盖率改善",loc='left',fontsize=11,color=NAVY)
ax.text(.02,.96,f"对数位置: WIS 改善 {int((p.dWIS_ls<0).sum())}/{len(p)},覆盖改善 {int((p.dCOV_ls>0).sum())}/{len(p)}",
        transform=ax.transAxes,fontsize=8.5,color=NAVY,va='top')
ax.text(.02,.90,f"等宽平移: WIS 改善 {int((p.dWIS_add<0).sum())}/{len(p)},覆盖改善 {int((p.dCOV_add>0).sum())}/{len(p)}",
        transform=ax.transAxes,fontsize=8.5,color=GOLD,va='top')
ax.legend(frameon=False,fontsize=8.5,loc='lower right')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(color="#E2E8F0",lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('/workspace/out/fig7-models.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 5 growth ----------
t=pd.read_csv('hub/target-data/target-hospital-admissions.csv',parse_dates=['date'])
t['location']=t.location.astype(str); t=t.sort_values(['location','date'])
t['g']=np.log((t.value+1)/(t.groupby('location').value.shift(1)+1))
e2=e.merge(t[['date','location','g']],left_on=['target_end_date','location'],right_on=['date','location'],how='left')
e2['gbin']=pd.cut(e2.g,[-9,-0.15,-0.05,0.05,0.15,9],labels=['下降','缓降','平稳','缓升','急升'])
g=e2.groupby('gbin',observed=True).agg(n=('y','size'),cov=('orig_cov95','mean'),above=('y',lambda s: np.nan))
# recompute above share
tmp=e2.assign(above=(e2.y>e2.q975).astype(float)).groupby('gbin',observed=True).agg(n=('y','size'),cov=('orig_cov95','mean'),above=('above','mean'))
fig,ax=plt.subplots(figsize=(6.4,4.2))
cols=[GREEN,GREEN, GREY, GOLD, RUST]
ax.bar(tmp.index.astype(str),tmp['cov'],color=cols,width=.62)
ax.axhline(.95,color='#0F172A',ls='--',lw=1); ax.text(4.45,.962,'名义 95%',fontsize=8,color='#0F172A',ha='right')
for i,(idx,r) in enumerate(tmp.iterrows()):
    ax.text(i,r['cov']+.015,f"{r['cov']:.2f}",ha='center',fontsize=9,color='#0F172A')
    ax.text(i,.05,f"n={int(r.n)}",ha='center',fontsize=8,color='white')
ax.set_ylim(0,1.05); ax.set_ylabel("95% 区间经验覆盖率"); ax.set_xlabel("目标周的对数增长率")
ax.set_title("覆盖率随增长率下降:加速段是主要缺口",loc='left',fontsize=11,color=NAVY)
_f=e2[e2.gbin=='急升']; _x=_f[_f.ph4!='turn_peak']
ax.text(.02,-.20,f"急升组剔除峰前转折后仍为 {_x.orig_cov95.mean():.3f}(n={len(_x):,})",transform=ax.transAxes,fontsize=8,color=GREY)
print('growth n',tmp['n'].tolist(),'excl',len(_x))
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(axis='y',color="#E2E8F0",lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('/workspace/out/fig6-growth.png',dpi=220,facecolor='white',bbox_inches='tight')
print("saved figures")
