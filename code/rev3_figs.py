from paths import P, F
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
for c in ["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei"]:
    if c in [f.name for f in fm.fontManager.ttflist]: plt.rcParams["font.family"]=c; break
plt.rcParams["axes.unicode_minus"]=False
NAVY="#1E3A5F"; RUST="#C85A32"; GREEN="#2E6F5E"; GREY="#64748B"; GOLD="#B08968"

L=pd.read_csv(P('out/rev2_lambda.csv'))
H=pd.read_csv(P('out/rev2_horizon.csv'))

fig,ax=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1,1.1]})

# panel A: log-WIS components, peak
def _c(v):
    r=L[(L.phase=='turn_peak')&(L.variant==v)].iloc[0]
    return [r['med'],r['width'],r['below'],r['above']]
comp={'orig':_c('orig'),'logshift':_c('logshift')}
labels=['中位数','宽度','下界外','上界外']; cols=[GREY,GREEN,GOLD,RUST]
x=np.arange(2); bot=np.zeros(2)
for i,(lab,c) in enumerate(zip(labels,cols)):
    v=np.array([comp['orig'][i],comp['logshift'][i]])
    ax[0].bar(x,v,bottom=bot,color=c,width=.55,label=lab,edgecolor='white',lw=.6)
    for j in range(2):
        if v[j]>.05: ax[0].text(x[j],bot[j]+v[j]/2,f'{v[j]:.3f}',ha='center',va='center',fontsize=8,color='white')
    bot+=v
for j in range(2): ax[0].text(x[j],bot[j]+.012,f'{bot[j]:.3f}',ha='center',fontsize=9,color=NAVY,fontweight='bold')
ax[0].set_xticks(x); ax[0].set_xticklabels(['原始','对数位置校正'],fontsize=9.5)
ax[0].set_ylabel('对数 WIS 分量',fontsize=9.5); ax[0].set_ylim(0,.62)
ax[0].legend(frameon=False,fontsize=8.2,ncol=2,loc='upper right')
ax[0].annotate('宽度项 0.1010 → 0.1010\n(相对宽度完全未变)',xy=(0.5,.115),xytext=(0.40,.235),
    ha='right',fontsize=8.2,color=GREEN,arrowprops=dict(arrowstyle='->',color=GREEN,lw=.9))
ax[0].set_title('A  对数尺度上,降幅全部来自上界外惩罚',loc='left',fontsize=10.5,color=NAVY)

# panel B: lambda profile
for ph,lab,c,mk in [('turn_peak','峰前转折',RUST,'o'),('post_peak','峰后反转',GREY,'s')]:
    s=L[(L.phase==ph)&L.lam.notna()].sort_values('lam')
    ax[1].plot(s['cov'],s['lwis'],marker=mk,color=c,lw=1.6,ms=5,label=lab)
    for _,r in s.iterrows():
        if r.lam in (1.0,1.4):
            ax[1].annotate(f"λ={r.lam:g}",(r['cov'],r['lwis']),textcoords='offset points',
                xytext=(4,-11) if ph=='turn_peak' else (-30,6),fontsize=8,color=c)
ax[1].set_xlabel('95% 覆盖率',fontsize=9.5); ax[1].set_ylabel('对数 WIS',fontsize=9.5)
ax[1].legend(frameon=False,fontsize=8.5,loc='lower left')
ax[1].set_title('B  固定中心后改变相对宽度 λ',loc='left',fontsize=10.5,color=NAVY)
for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
    a.tick_params(labelsize=8.5)
fig.suptitle('中心解决大半,宽度补上剩余覆盖率',fontsize=12.5,x=.01,ha='left',y=1.02)
fig.tight_layout(); fig.savefig(F('fig3-decomp.png'),dpi=220,facecolor='#FFFFFF',bbox_inches='tight')
plt.close(fig)

# fig7 per horizon
fig,ax=plt.subplots(1,2,figsize=(10,3.9))
w=.36; x=np.arange(len(H))
ax[0].bar(x-w/2,H['cov'],w,color=GREY,label='原始')
ax[0].bar(x+w/2,H['cov_corr'],w,color=NAVY,label='对数位置')
ax[0].axhline(.95,color=RUST,ls='--',lw=1)
ax[0].text(.02,.958,'名义 95%',fontsize=7.5,color=RUST,transform=ax[0].get_yaxis_transform())
ax[0].set_xticks(x); ax[0].set_xticklabels([f'h={int(h)}' for h in H.horizon])
ax[0].set_ylim(0,1.02); ax[0].set_ylabel('95% 覆盖率',fontsize=9)
ax[0].legend(frameon=False,fontsize=8.5,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.13))
ax[0].set_title('A  峰前覆盖率按预测期',loc='left',fontsize=10.5,color=NAVY)
ax[1].plot(x,H['pabove']*100,marker='o',color=RUST,lw=1.6,ms=5)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'h={int(h)}' for h in H.horizon])
ax[1].set_ylabel('观测高于上界的比例 (%)',fontsize=9)
ax[1].set_ylim(0,60)
ax[1].set_title('B  单边失误在四个预测期上都在',loc='left',fontsize=10.5,color=NAVY)
for a in ax:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False); a.tick_params(labelsize=8.5)
fig.tight_layout(); fig.savefig(F('fig5-horizon.png'),dpi=220,facecolor='#FFFFFF',bbox_inches='tight')
print('saved')
