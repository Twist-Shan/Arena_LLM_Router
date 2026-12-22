"""Cost–performance traces on held-out votes and separate monotone envelopes."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.patches import Patch
from matplotlib import patheffects as fx
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'local'/'ope'
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font

INK='#142e43'; DIM='#486275'; GRID='#dce5eb'
FIX='#b65b24'; MIX='#285ba5'; ROUTE='#007462'
STYLE=[('fixed','固定单模型',FIX,'-'), ('random','随机混合',MIX,(0,(4,2))), ('personal','个性化路由',ROUTE,'-')]
plt.rcParams.update({'font.family':chinese_font(),'font.size':10,'pdf.fonttype':42,
  'text.color':INK,'axes.labelcolor':DIM,'axes.unicode_minus':False,'ytick.color':DIM,
  'xtick.color':DIM,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
  'axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,
  'axes.spines.bottom':False})

def read(name,est,**filters):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['estimator']==est and all(r[k]==v for k,v in filters.items())]
    return np.array([[float(r[k]) for k in ('budget','value','low','high')] for r in rows]).T

def setup(ax,xticks=True):
    ax.set_xscale('log')
    ticks=[.25,.5,1,2,3,5,7,10,16]
    ax.set_xlim(.205,16.25)
    ax.set_xticks(ticks,[f'{b:g}' for b in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelbottom=xticks,pad=6,labelsize=10)
    ax.grid(axis='y',color=GRID,lw=.78)
    for b in [1,5,10]:
        ax.axvline(b,lw=.85,color='#a5b8c5',ls=(0,(3,3)),zorder=0)
    if xticks:ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=9)

def header(fig,title,sub):
    fig.text(.052,.929,title,fontsize=20,weight='bold')
    fig.text(.053,.875,sub,color=DIM,fontsize=11.4)
    fig.text(.95,.935,'ARENA    /    五折交叉拟合',ha='right',color=ROUTE,weight='bold',fontsize=10.5)
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=2.2,label=l) for _,l,c,ls in STYLE],
        loc='upper center',bbox_to_anchor=(.5,.863),ncol=3,columnspacing=2.7,handlelength=2.7,fontsize=11,
        frameon=False)

def curves(ax,est,env=False):
    setup(ax,env)
    ax.set_ylim(38 if env else 42,87 if env else 83)
    ticks=[40,50,60,70,80] if env else [45,55,65,75]
    ax.set_yticks(ticks,[f'{b}%' for b in ticks])
    for k,l,c,ls in STYLE:
        x,y,lo,hi=read('envelope' if env else 'curves',est,method=k)
        step=(k=='fixed') or env
        ax.fill_between(x,100*lo,100*hi,step='post' if step else None,color=c,alpha=.092,edgecolor='none')
        ax.plot(x,100*y,drawstyle='steps-post' if step else 'default',color=c,ls=ls,lw=1.9 if k!='personal' else 2.05)
    ax.set_title('IPS    逆概率加权' if est=='ips' else 'DR    双重稳健估计',loc='left',weight='bold',fontsize=13,pad=12)
    if est=='ips':ax.set_ylabel('平均胜率估计',labelpad=9,fontsize=11)

def plot(env=False):
    fig=plt.figure(figsize=(12.4,7.6 if env else 9))
    if env:
        header(fig,'预算内最高估计胜率随成本的变化','经验 Pareto 前沿，允许沿用更低预算的策略。阴影为覆盖全部预算和策略的 95% 同时置信带。')
    else:
        header(fig,'同一预算下，按题选模型是否更好？','25 款同期模型，9,200 道首问，9,362 张人类偏好票。上图比较三种策略，下图直接比较同一批题上的胜率差。')
    for h,est in enumerate(('ips','dr')):
        left=.092+h*.474
        ax=fig.add_axes([left,.208 if env else .465,.389,.523 if env else .283])
        curves(ax,est,env)
        if env: continue
        b=fig.add_axes([left,.166,.389,.209])
        setup(b)
        b.set_ylim(-11,11)
        b.set_yticks([-10,-5,0,5,10])
        if not h:b.set_ylabel('胜率差（百分点）',labelpad=10,fontsize=11)
        b.set_title('个性化路由 − 随机混合',loc='left',fontsize=11.5,weight='bold',pad=9)
        x,y,lo,hi=read('gains',est,baseline='random')
        b.fill_between(x,lo,hi,color='#d5ede8',alpha=.95,edgecolor='none')
        b.axhline(0,color=INK,lw=1.0)
        b.plot(x,y,color=ROUTE,lw=1.9)
        for pos in [1,5,10]:
            v=y[np.where(x==pos)[0][0]]
            b.scatter(pos,v,color=ROUTE,s=30,edgecolor='white',lw=.9,zorder=5)
            tag=b.annotate(f'{v:+.2f}'.replace('-','−'),(pos,v),xytext=(0,12 if v>0 else -18),
                textcoords='offset points',color=ROUTE,fontsize=10,weight='bold',ha='center',zorder=6)
            tag.set_path_effects([fx.withStroke(linewidth=3, foreground='white')])
    if env:
        fig.text(.052,.065,'各预算取不超过该上限的最佳样本估计，点估计可能偏高。正式策略比较使用预先确定的策略，详见同预算对照图。',fontsize=10.5,color=DIM)
        fig.text(.052,.029,'费用按历史单价与训练折的平均可见 token 数估计。区间以拟合结果为条件，未计入配对概率模型可能存在的系统偏差。',fontsize=10,color=DIM)
    else:
        fig.text(.052,.057,'阴影为按首问配对计算的逐点 95% 置信区间。各策略在训练折选择，保留评估中的波动，未根据留出胜率重新选点。',fontsize=10.3,color=DIM)
        fig.text(.052,.025,'胜率按其余 24 款对手等权估计。历史配对概率由数据拟合，成本按历史费率与可见 token 数估算，未计入隐藏推理和路由费用。',fontsize=10,color=DIM)
    for ext in ('png','pdf'):
        fig.savefig(OUT/(('pareto' if env else 'comparison')+'.'+ext),dpi=148,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    plot()
    plot(True)
