"""Pointwise paired 95% intervals for the saved five-fold policy contrasts."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
r=Path(__file__).resolve().parents[1]/'local/best_selection'
data=np.load(r/'topk.npz')
y=data['gain'];lo,hi=data['ci']
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
ink='#102e46'; gray='#475e71'
fig,axes=plt.subplots(2,1,figsize=(11.5,8.8))
fig.subplots_adjust(top=.83,bottom=.108,hspace=.56,left=.085,right=.965)
fig.text(.034,.949,'不限预算时，扩大候选池能提高按题选模的收益吗？',fontproperties=font,fontsize=21,color=ink)
fig.text(.035,.898,'相对全局冠军的胜率差（百分点）   /   11,911 道题   /   竖线为逐点 95% 置信区间',fontproperties=font,fontsize=12,color=gray)
for i,ax in enumerate(axes):
    ax.set_title(['A    全量题面模型','B    十维需求模型'][i],loc='left',fontproperties=font,fontsize=15,pad=10,color=ink)
    ax.set_ylim([(-7.6,1.2),(-.84,.56)][i])
    ax.set_yticks([[-7,-6,-5,-4,-3,-2,-1,0,1],[-.8,-.6,-.4,-.2,0,.2,.4]][i])
    ax.grid(axis='y',color='#dce6eb',lw=.8)
    ax.axhline(0,color=ink,lw=1.2,ls='--')
    ax.set_xticks(range(5),['Top 2','Top 3','Top 5','Top 10','Top 29'])
    ax.tick_params(axis='both',length=0,pad=7,labelsize=11,colors=gray)
    ax.set_xlim(-.48,4.48)
    for sp in ax.spines.values():sp.set_visible(False)
    for h,(name,c,sym) in enumerate([('IPS','#b35421','s'),('DR','#00796f','o')]):
        sl=slice(5*i,5*i+5)
        v=y[sl,h];x=np.arange(5)+(h-.5)*.28
        ax.errorbar(x,v,yerr=[v-lo[sl,h],hi[sl,h]-v],color=c,lw=1.6,fmt=sym+'-',ms=7,capsize=5,capthick=1.5,label=name,zorder=4)
        for j,t in enumerate(v):
            ax.annotate(f'{t:.{2+i}f}',(x[j],t),xytext=((1 if h else -1)*9,6 if h else -15),textcoords='offset points',ha='left' if h else 'right',color=c,fontsize=10.4,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.6,alpha=.94),zorder=5)
    if i==0:ax.legend(loc='lower right',bbox_to_anchor=(1,1.21),ncol=2,frameon=False,fontsize=12)
fig.text(.035,.023,'横轴为每折训练排名前 K 款可选模型，按档等距排列。两图纵轴范围不同。虚线表示与 Gemini 2.5 Pro 持平。',fontproperties=font,fontsize=11,color=gray)
fig.savefig(r/'topk.png',dpi=200)
fig.savefig(r/'topk_preview.png',dpi=90)
