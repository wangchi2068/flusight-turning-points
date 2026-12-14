import pandas as pd, numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for c in ["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei"]:
    if c in [f.name for f in fm.fontManager.ttflist]: plt.rcParams["font.family"]=c; break
plt.rcParams["axes.unicode_minus"]=False
NAVY="#1E3A5F"; RUST="#C85A32"; GREEN="#2E6F5E"; GREY="#64748B"; GOLD="#B08968"

d=pd.read_pickle('out/recal.pkl'); e=d[(d.model=='FluSight-ensemble')&(d.location!='US')&(d.season<2026)]
truth=pd.read_csv('hub/target-data/target-hospital-admissions.csv',parse_dates=['date'])
truth['location']=truth.location.astype(str)
ev=pd.read_csv('out/events.csv',parse_dates=['event_date'])

# ---------- Fig 1 ----------
fig,ax=plt.subplots(1,2,figsize=(12.4,4.2),gridspec_kw={'width_ratios':[1.55,1]})
us=truth[truth.location=='US'].sort_values('date'); us=us[us.date>='2023-08-01']
ax[0].plot(us.date,us.value,color=NAVY,lw=1.6)
ue=ev[(ev.location=='US')&(ev.season>=2023)]
for _,r in ue.iterrows():
    ax[0].scatter(r.event_date,r.level,marker='v' if r.type=='peak' else '^',
                  s=46,color=RUST if r.type=='peak' else GREEN,zorder=5,
                  edgecolor='white',linewidth=.8)
ax[0].set_title("A  美国全国周住院,检测到的峰与谷",loc='left',fontsize=11,color=NAVY)
ax[0].set_ylabel("周住院人数"); ax[0].grid(axis='y',color="#E2E8F0",lw=.7); ax[0].set_axisbelow(True)
for s in ['top','right']: ax[0].spines[s].set_visible(False)

phases=['turn_peak','turn_trough','stable']; labs=['峰前转折','谷底转折','稳定期']
subs=[e[(e.phase=='turn')&(e.type=='peak')],e[(e.phase=='turn')&(e.type=='trough')],e[e.phase=='stable']]
comp=np.array([[s.orig_wis_width.sum(),s.orig_wis_pen_above.sum(),s.orig_wis_pen_below.sum(),
                s.orig_wis.sum()-(s.orig_wis_width.sum()+s.orig_wis_pen_above.sum()+s.orig_wis_pen_below.sum())] for s in subs])
comp=comp/comp.sum(1,keepdims=True)
bot=np.zeros(3)
for j,(lab,c) in enumerate(zip(['宽度','预测不足(观测高于上界)','预测过度(观测低于下界)','中位数项'],[GREY,RUST,GREEN,"#CBD5E1"])):
    ax[1].bar(labs,comp[:,j],bottom=bot,color=c,label=lab,width=.6); bot+=comp[:,j]
for i,v in enumerate(comp):
    ax[1].text(i,1.02,f"n={len(subs[i])}",ha='center',fontsize=8.5,color=GREY)
ax[1].set_ylim(0,1.10); ax[1].set_ylabel("WIS 分量占比")
ax[1].set_title("B  分数损失来自哪里",loc='left',fontsize=11,color=NAVY)
ax[1].legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=2)
for s in ['top','right']: ax[1].spines[s].set_visible(False)
fig.suptitle(f"转折点上的失败是单边的:{comp[0,1]*100:.1f}% 的 WIS 来自预测不足",fontsize=12.5,x=0.01,ha='left',y=1.0)
fig.tight_layout(rect=[0,0,1,.95]); fig.savefig('/workspace/out/fig1-failure.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 2 ----------
fig,ax=plt.subplots(1,2,figsize=(12.2,4.2),gridspec_kw={'width_ratios':[1.35,1]})
V=['orig','center','scale','both']; VL=['原始','中心校正','尺度校正','两者']
cols=[GREY,NAVY,GREEN,RUST]; x=np.arange(3); w=.2
for k,(v,lab,c) in enumerate(zip(V,VL,cols)):
    vals=[subs[i][f'{v}_cov95'].mean() for i in range(3)]
    ax[0].bar(x+(k-1.5)*w,vals,w,color=c,label=lab)
ax[0].axhline(.95,color='#0F172A',ls='--',lw=1); ax[0].text(0.02,.962,'名义 95%',fontsize=8,color='#0F172A',ha='left')
ax[0].set_xticks(x); ax[0].set_xticklabels(labs); ax[0].set_ylim(0,1.02)
ax[0].set_ylabel("95% 区间经验覆盖率"); ax[0].legend(frameon=False,fontsize=8,ncol=4,loc='upper center',bbox_to_anchor=(0.5,-0.12))
ax[0].set_title("A  四种处理的分阶段覆盖率",loc='left',fontsize=11,color=NAVY)
for s in ['top','right']: ax[0].spines[s].set_visible(False)

R=json.load(open('out/infer.json'))
names=['turn_peak','turn_trough','stable']; nl=['峰前转折','谷底转折','稳定期']
dw=[R[n]['dWIS'] for n in names]; lo=[R[n]['dWIS_lo'] for n in names]; hi=[R[n]['dWIS_hi'] for n in names]
orig=[subs[i].orig_wis.mean() for i in range(3)]
pct=[100*a/b for a,b in zip(dw,orig)]; pl=[100*a/b for a,b in zip(lo,orig)]; ph=[100*a/b for a,b in zip(hi,orig)]
ax[1].barh(nl,pct,color=[RUST if v>0 else GREEN for v in pct],height=.5)
ax[1].errorbar(pct,nl,xerr=[np.array(pct)-pl,np.array(ph)-pct],fmt='none',ecolor='#0F172A',capsize=6,lw=1.3)
ax[1].axvline(0,color='#0F172A',lw=1)
ax[1].set_xlabel("中心校正带来的 WIS 变化(%)")
ax[1].set_title("B  同一处理,三个方向",loc='left',fontsize=11,color=NAVY)
for s in ['top','right']: ax[1].spines[s].set_visible(False)
fig.suptitle("中心校正救得了峰前,救不了谷底,还会拖累稳定期",fontsize=12.5,x=0.01,ha='left',y=1.0)
fig.tight_layout(rect=[0,0,1,.95]); fig.savefig('/workspace/out/fig2-recal.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 3 ----------
fr=json.load(open('out/frontier.json'))
fig,ax=plt.subplots(figsize=(6.4,4.4))
for lab,c,mk,orig_pt in [('turn_peak',NAVY,'o',(0.513,426.6)),('stable',GREEN,'s',(0.936,63.5))]:
    a=np.array(fr[lab]); ax.plot(a[:,2],a[:,1],color=c,lw=1.8,marker=mk,ms=3.5,label='峰前转折' if lab=='turn_peak' else '稳定期')
    i=np.argmin(np.abs(a[:,0]-1.0)); ax.scatter(a[i,2],a[i,1],s=90,facecolor='white',edgecolor=c,lw=1.8,zorder=5)
    ax.annotate('λ=1',(a[i,2],a[i,1]),textcoords='offset points',
                xytext=(-32,-16) if lab=='turn_peak' else (-30,10),fontsize=8.5,color=c)
    ax.scatter(*orig_pt,s=60,color=RUST,zorder=5); ax.annotate('原始',orig_pt,textcoords='offset points',xytext=(6,-13),fontsize=8.5,color=RUST)
    j=np.argmin(np.abs(a[:,2]-0.95)); ax.scatter(a[j,2],a[j,1],marker='*',s=140,color=GOLD,zorder=6)
    ax.annotate(f'λ={a[j,0]:.2f}',(a[j,2],a[j,1]),textcoords='offset points',
                xytext=(12,2) if lab=='turn_peak' else (10,-14),fontsize=8,color=GOLD)
ax.axhline(426.6,color=RUST,ls=':',lw=.9,alpha=.6)
ax.axvline(.95,color='#0F172A',ls='--',lw=.9); ax.text(.952,512,'0.95',fontsize=8,color='#0F172A',va='top')
ax.set_xlabel("95% 区间经验覆盖率"); ax.set_ylabel("平均 WIS")
ax.set_title("覆盖率与 WIS 的前沿:名义覆盖并不总是更贵",loc='left',fontsize=11,color=NAVY)
ax.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(0.5,-0.15),ncol=2)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(color="#E2E8F0",lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('/workspace/out/fig3-frontier.png',dpi=220,facecolor='white',bbox_inches='tight')

# ---------- Fig 4 ----------
p=pd.read_csv('out/per_model.csv')
fig,ax=plt.subplots(figsize=(6.4,4.4))
sc=ax.scatter(100*(p.cov1-p.cov0),p.dWISpct,s=np.clip(p.n/6,12,110),color=NAVY,alpha=.55,edgecolor='white',lw=.7)
ax.axhline(0,color='#0F172A',lw=1); ax.axvline(0,color='#0F172A',lw=1)
ax.set_xlabel("Δ 覆盖率(百分点)"); ax.set_ylabel("Δ WIS(%)")
ax.set_ylim(-60,80)
ax.annotate("Stevens-ILIForecast\n+205%,已超出坐标",(54,74),fontsize=7.5,color=GREY,ha='right',va='top')
ax.set_title("71 个模型:覆盖率普遍改善,WIS 改善并不普遍",loc='left',fontsize=11,color=NAVY)
ax.text(.02,.96,f"WIS 改善 {int((p.dWISpct<0).sum())}/{len(p)}   覆盖率改善 {int((p.dCOV>0).sum())}/{len(p)}",
        transform=ax.transAxes,fontsize=9,color=GREY,va='top')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.grid(color="#E2E8F0",lw=.7); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('/workspace/out/fig4-models.png',dpi=220,facecolor='white',bbox_inches='tight')
print("figures saved")
