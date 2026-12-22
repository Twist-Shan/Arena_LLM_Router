"""Figures use aggregate results only."""
import csv,logging,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'local/objectives'
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
INK,DIM,GRID='#172e43','#4c667b','#d9e2eb'
WARM,BLUE,TEAL='#be551d','#335fbc','#007966'
STYLE=[('random','随机分配','#445565',(0,(3.2,2.2)),''),
       ('logloss','Log-loss',BLUE,'-','o'),('ranking','Ranking Loss',WARM,'-','^'),
       ('policy','Policy Value',TEAL,'-','s')]
plt.rcParams.update({'font.family':chinese_font(),'font.size':10.5,'pdf.fonttype':42,
    'text.color':INK,'axes.labelcolor':DIM,'axes.unicode_minus':False,'ytick.color':DIM,
    'xtick.color':DIM,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    **{'axes.spines.'+k:False for k in ['left','right','bottom','top']}})
def read(file):
    with (OUT/(file+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
front=read('pareto')
gap=read('contrasts')
caps=[.25,.5,1,2,3,5,7,10,12,16]
def series(rows,est,method,base='random',points=False):
    data=[r for r in rows if r['estimator']==est and r['method']==method
        and r.get('baseline','random')==base and (not points or float(r['budget']) in caps)]
    col='value' if 'value' in data[0] else 'change_pp'
    values=np.array([[float(r[k]) for k in ['budget',col,'low','high']] for r in data]).T
    if col=='value':values[1:]*=100
    return values
def header(fig,title,sub):
    fig.text(.054,.931,title,weight='bold',size=20)
    fig.text(.055,.881,sub,color=DIM,size=11.3)
    fig.text(.95,.939,'ARENA    /    五折交叉拟合',color=TEAL,weight='bold',ha='right',size=10.5)
def decorate(ax):
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.tick_params(labelsize=10,pad=6)
def xlog(ax):
    ax.set_xscale('log');ax.set_xlim(.205,16.4)
    ticks=[.25,.5,1,2,3,5,7,10,16]
    ax.set_xticks(ticks,[f'{x:g}' for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(5,ls=(0,(3,3)),color='#96adbc',lw=1.,zorder=1)
    decorate(ax)
def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(OUT/(name+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
def main():
    fig=plt.figure(figsize=(12.5,9.15))
    header(fig,'固定模型占比后，哪种训练目标更能改善分配？',
       '十维 Prompt Embedding   /   25 款同期模型   /   9,200 道首问   /   9,362 张人类偏好票')
    fig.legend(handles=[Line2D([],[],color=c,lw=2,ls=ls,marker=mk,ms=6,label=lab)
                for _,lab,c,ls,mk in STYLE],loc='upper center',bbox_to_anchor=(.5,.862),
                frameon=False,ncol=4,columnspacing=2.65,handlelength=2.65,fontsize=11)
    for h,est in enumerate(['ips','dr']):
        xx=.088+h*.472
        ax=fig.add_axes([xx,.493,.397,.25])
        xlog(ax)
        ax.set_title(('IPS    逆概率加权' if h==0 else 'DR    双重稳健估计'),loc='left',size=13,weight='bold',pad=12)
        ax.set_ylim(40,88);ticks=[45,55,65,75,85]
        ax.set_yticks(ticks,[f'{v}%' for v in ticks])
        if not h:ax.set_ylabel('预算内最高估计胜率',labelpad=10)
        for name,label,col,ls,_ in STYLE[1:]+STYLE[:1]:
            x,y,l,u=series(front,est,name)
            ax.fill_between(x,l,u,step='post',alpha=.066,facecolor=col,edgecolor='none')
            ax.step(x,y,where='post',lw=1.85 if name!='random' else 1.65,ls=ls,color=col)
        ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=7)
        bx=fig.add_axes([xx,.166,.397,.186]);decorate(bx)
        bx.set_title('相同预算下，各训练目标相对随机分配的增益',loc='left',pad=10,size=11.5,weight='bold')
        bx.axhline(0,lw=1,color=INK)
        bx.axvspan(4.54,5.46,facecolor='#edf2f6',zorder=-1)
        if not h:bx.set_ylabel('胜率差（百分点）',labelpad=10)
        bx.set_xlim(-.55,len(caps)-.45);bx.set_ylim(-5,8)
        bx.set_xticks(range(len(caps)),[f'{b:g}' for b in caps])
        bx.set_yticks([-4,-2,0,2,4,6,8]);bx.set_xlabel('预算上限（美元 / 千次请求）',labelpad=8)
        for ix,(name,_,col,ls,mk) in enumerate(STYLE[1:]):
            x,y,l,u=series(gap,est,name,points=True)
            np.testing.assert_array_equal(x,caps)
            bx.errorbar(np.arange(len(x))+(ix-1)*.217,y,yerr=np.array([y-l,u-y]),
                 fmt=mk,ms=5.2,color=col,ecolor=col,elinewidth=1.22,capsize=2.25,mew=.85,mec='white',zorder=3)
    fig.text(.055,.058,'上图为经验 Pareto 前沿，允许沿用较低预算的策略，阴影为 95% 同时置信带。下图逐档直接配对，误差线为逐点 95% 区间。',size=10.2,color=DIM)
    fig.text(.055,.026,'各方法在每折的模型调用占比相同。折内按首问重抽 3,000 次并重新分配配额。费用按历史价格与可见 token 长度估计。',size=10.1,color=DIM)
    save(fig,'frontier')
def differences():
    fig=plt.figure(figsize=(12.35,9.5))
    header(fig,'与原有 Log-loss 相比，改变训练目标有多少收益？',
      '每折内固定模型和调用比例，直接比较同一批题的偏好胜率。正值表示左侧所列方法估计更好。')
    for c,est in enumerate(('ips','dr')):
        for r,(name,base,label,col) in enumerate([
           ('ranking','logloss','Ranking Loss − Log-loss',WARM),
           ('policy','logloss','Policy Value − Log-loss',TEAL),
           ('policy','ranking','Policy Value − Ranking Loss',BLUE)]):
            ax=fig.add_axes([.088+c*.47,.628-r*.25,.397,.165])
            xlog(ax)
            if r==0:ax.set_title('IPS    逆概率加权' if not c else 'DR    双重稳健估计',loc='left',weight='bold',pad=17,size=13)
            ax.set_ylim(-8,8);ax.set_yticks([-6,-3,0,3,6])
            ax.axhline(0,color=INK,lw=1.)
            if not c:ax.set_ylabel('胜率差（百分点）',labelpad=8)
            if r==2:ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=8)
            x,y,l,u=series(gap,est,name,base)
            ax.fill_between(x,l,u,color=col,alpha=.135,edgecolor='none')
            ax.plot(x,y,color=col,lw=1.7)
            ax.text(.024,.92,label,transform=ax.transAxes,color=col,weight='bold',size=10.3,
                va='top',bbox=dict(facecolor='white',alpha=.88,pad=.6,edgecolor='none'))
    fig.text(.055,.028,'阴影为配对重抽样的逐点 95% 区间。对全部预算、方法对与两种估计量同时校正后，所有差值区间均包含零。',color=DIM,size=10.45)
    save(fig,'differences')
if __name__=='__main__':
    main()
    differences()
