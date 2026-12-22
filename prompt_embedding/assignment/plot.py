"""Aggregate-only publication figures for the quota-matched experiment."""
import csv,sys,logging
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib import patheffects as fx
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'local'/'assignment'
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
INK='#152c41'; DIM='#4c6579'; GRID='#dae3ea'
BLUE='#2e59a1'; GREEN='#007669'; AMBER='#ae511b'
plt.rcParams.update({'font.family':chinese_font(),'font.size':10.5,'pdf.fonttype':42,
    'text.color':INK,'axes.labelcolor':DIM,'axes.unicode_minus':False,'ytick.color':DIM,
    'xtick.color':DIM,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    **{'axes.spines.'+k:False for k in ['left','right','bottom','top']}})

def series(file,est,name):
    with (OUT/(file+'.csv')).open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['estimator']==est and r['policy']==name]
    if file=='contrasts':
        return np.array([[float(r[k]) for k in ('budget','gain_pp','low','high')] for r in rows]).T
    return np.array([[float(r['budget']),*[100*float(r[k]) for k in ('value','low','high')]] for r in rows]).T

def axes(ax,top=False):
    ax.set_xscale('log')
    ticks=[.25,.5,1,2,3,5,7,10,16]
    ax.set_xlim(.205,16.25)
    ax.set_xticks(ticks,[f'{b:g}' for b in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelbottom=not top,pad=6,labelsize=10)
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.axvline(5,ls=(0,(3,3)),lw=1.15,color='#93a8b8',zorder=1)
    if not top:ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=9)

def figure(primary=True):
    fig=plt.figure(figsize=(12.6,9.05))
    title='固定模型调用比例，按题分配能多赢多少？' if primary else '调用比例不变，比较两种题面表示'
    subtitle='25 款模型  /  9,200 道首问  /  9,362 张偏好票      每折、每个预算下，两种分配方法的模型占比与估计费用相同。' if primary else '未经事后筛选的同预算估计。完整表示沿用上一轮的 MiniLM、题面标签、结构特征、十维需求和区分度。'
    fig.text(.055,.93,title,size=20,weight='bold')
    fig.text(.055,.88,subtitle,color=DIM,size=11.2)
    fig.text(.95,.936,'ARENA    /    五折交叉拟合',ha='right',color=GREEN,weight='bold',size=10.5)
    styles=[('random','随机分配',BLUE,(0,(4,2))),('ten','十维 Prompt Embedding',GREEN,'-')]
    if not primary:styles.append(('full','完整题面表示',AMBER,'-'))
    fig.legend(handles=[Line2D([],[],color=c,ls=ls,lw=2.4,label=l) for _,l,c,ls in styles],
            loc='upper center',bbox_to_anchor=(.5,.866),ncol=3,columnspacing=2.8,
            handlelength=2.9,fontsize=11,frameon=False)
    for h,est in enumerate(['ips','dr']):
        left=.091+.47*h
        a=fig.add_axes([left,.461,.395,.284])
        axes(a,True)
        a.set_title(('IPS    逆概率加权' if est=='ips' else 'DR    双重稳健估计'),loc='left',size=13,pad=13,weight='bold')
        a.set_ylim(41,87 if primary else 84)
        a.set_yticks([45,55,65,75,85] if primary else [45,55,65,75])
        a.set_yticklabels([f'{t:.0f}%' for t in a.get_yticks()])
        if h==0:a.set_ylabel('预算内最高估计胜率' if primary else '平均胜率估计',labelpad=10)
        for name,label,c,ls in styles[::-1]:
            x,y,lo,hi=series('pareto' if primary else 'curves',est,name)
            a.fill_between(x,lo,hi,step='post' if primary else None,color=c,
                           alpha=.105 if primary else .066,edgecolor='none')
            a.plot(x,y,drawstyle='steps-post' if primary else 'default',color=c,ls=ls,lw=2.1 if name=='ten' else 1.85)
        b=fig.add_axes([left,.164,.395,.201])
        axes(b)
        b.axhline(0,color=INK,lw=1.05)
        b.set_ylim(-5.6,9.0)
        b.set_yticks([-4,0,4,8])
        if not h:b.set_ylabel('胜率差（百分点）',labelpad=12)
        b.set_title('同预算增益  ·  十维分配减随机分配' if primary else '同预算增益  ·  各自减随机分配',loc='left',size=11.4,pad=9,weight='bold')
        for name,label,c,ls in styles[1:]:
            x,y,lo,hi=series('contrasts',est,name)
            b.fill_between(x,lo,hi,color=c,alpha=.14 if primary else .09,edgecolor='none')
            b.plot(x,y,color=c,lw=1.95)
            if primary:
                j=np.flatnonzero(x==5.)[0]
                b.scatter([5],[y[j]],s=41,c=GREEN,linewidth=1,edgecolor='white',zorder=6)
                tag=b.annotate(f'5 美元  ·  {y[j]:+.2f}',(5,y[j]),xytext=(0,19),textcoords='offset points',
                      ha='center',color=GREEN,weight='bold',fontsize=10.5)
                tag.set_path_effects([fx.withStroke(linewidth=3,foreground='white')])
    lines=['上图为经验 Pareto 前沿，可沿用较低预算下的最佳估计，阴影为 95% 同时置信带。下图逐档配对比较，阴影为逐点 95% 区间。',
           '按首问在每折内重抽样 3,000 次并重新分配配额。胜率对其余 24 款模型等权，成本按历史费率和可见输出长度估算。'] if primary else [
           '上图为每档预算下的直接估计，下图为与随机分配的配对差。所有阴影为按首问重抽样并重新分配配额的逐点 95% 区间。',
           '每档模型占比相同。曲线在切换模型组合时靠近，只有一款模型可供分配时，两种表示相对随机的增益均为零。']
    for i,line in enumerate(lines):fig.text(.055,.056-.031*i,line,fontsize=10.25,color=DIM)
    for ext in ['png','pdf']:
        fig.savefig(OUT/(('frontier' if primary else 'comparison')+'.'+ext),dpi=143,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    figure()
    figure(False)
