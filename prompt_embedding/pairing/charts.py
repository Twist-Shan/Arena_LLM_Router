"""Aggregate charts for power, detection thresholds and operating characteristics."""
import csv,logging,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
OUT=ROOT/'local/pairing'
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
INK='#122e43';MUTED='#4a6277';GRID='#dce5ec'
styles=[('arena','Arena 配对','#365fb2','o','-'),
        ('uniform','全池均匀配对','#677583','D',(0,(4,2))),
        ('candidate','候选模型优先','#bf5a1c','^',(0,(5,1.5))),
        ('disagreement','候选模型 + 分歧题优先','#007566','s','-')]
ticks=[0,.5,1,2,3,5]
mpl.rcParams.update({'font.family':chinese_font(),'font.size':11,'pdf.fonttype':42,
        'text.color':INK,'axes.labelcolor':MUTED,'axes.unicode_minus':False,
        'ytick.color':MUTED,'xtick.color':MUTED,'axes.axisbelow':True,
        'xtick.major.size':0,'ytick.major.size':0,
        **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
rows=load('grid')
mde={(r['mode'],r['method']):float(r['threshold']) for r in load('mde') if r['criterion']=='two_sided'}
def get(mode,est,col,short=False):
    return np.array([float(r[col]) for r in rows if r['mode']==mode and r['method']==est
                     and (not short or float(r['target']) in ticks)])
def chart(title,sub,height):
    fig=plt.figure(figsize=(12.8,height))
    fig.text(.048,.929,title,weight='bold',size=20)
    fig.text(.05,.88,sub,color=MUTED,size=11.2)
    fig.legend(handles=[Line2D([],[],lw=2.2,ls=ls,color=c,marker=mk,ms=5.2,label=lab)
               for _,lab,c,mk,ls in styles],loc='upper center',bbox_to_anchor=(.5,.857),ncol=4,
               columnspacing=2.4,handlelength=2.6,frameon=False,fontsize=11.2)
    return fig
def setup(ax):
    ax.grid(axis='y',color=GRID,lw=.8)
    ax.tick_params(labelsize=10,pad=6)
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
def power():
    fig=chart('固定 9,362 张偏好票，怎样更容易检出路由收益？',
        '每千次 5 美元    /    同一组 9,200 道首问和固定的十维路由规则    /    每档模拟 10,000 次    /    双侧 95% 区间',9.55)
    for j,est in enumerate(['ips','dr']):
        ax=fig.add_axes([.083+j*.47,.465,.405,.276]);setup(ax)
        ax.set_title('IPS    逆概率加权' if j==0 else 'DR    双重稳健估计',loc='left',pad=13,weight='bold',size=13)
        ax.set_xlim(-.07,5.54);ax.set_ylim(0,1.04)
        ax.set_xticks([0,.5,1,2,3,4,5],['0','0.5','1','2','3','4','5'])
        ax.set_yticks(np.arange(0,1.01,.2));ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel('真实胜率增益（百分点）',labelpad=7)
        if not j:ax.set_ylabel('双侧检验拒绝率',labelpad=9)
        ax.axhline(.8,color='#718696',lw=1.1,ls=(0,(2,3)))
        ax.axvspan(.94,1.06,color='#ecf1f4',lw=0,zorder=-2)
        for i,(m,lab,c,mk,ls) in enumerate(styles):
            x=get(m,est,'target');y=get(m,est,'power')
            use=np.isin(x,ticks)
            ax.plot(x,y,ls=ls,color=c,lw=2.05)
            ax.fill_between(x,get(m,est,'power_mc_lo'),get(m,est,'power_mc_hi'),color=c,alpha=.12,edgecolor='none')
            ax.scatter(x[use],y[use],s=32,marker=mk,c=c,edgecolor='white',lw=.65,zorder=4)
        ax.text(.987,.685,'80% 检出率',ha='right',transform=ax.transAxes,size=10,color=MUTED,
                bbox=dict(facecolor='white',pad=.8,alpha=.95,edgecolor='none'))
    ax=fig.add_axes([.051,.112,.90,.25])
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ax.text(.008,.938,'配对机制',weight='bold',size=11.5)
    ax.text(.429,.938,'80% 检出门槛（百分点）',ha='center',weight='bold',size=11.5)
    ax.text(.729,.938,'真实收益 +1 时的功效',ha='center',weight='bold',size=11.5)
    ax.text(.938,.938,'有效对局¹',ha='center',weight='bold',size=11.5)
    for l,r in [(0,.26),(.29,.565),(.585,.867),(.885,1)]:
        ax.plot([l,r],[.864,.864],lw=1,color='#b6c7d2')
    xpos=[.37,.49,.665,.79,.939]
    for xx,h in zip(xpos,['IPS','DR','IPS','DR','平均张数']):ax.text(xx,.738,h,color=MUTED,ha='center',size=10.4)
    for i,(m,lab,c,mk,_) in enumerate(styles):
        y=.593-i*.148
        if i==3:ax.axhspan(y-.07,y+.069,facecolor='#e9f5f1',lw=0)
        ax.scatter(.015,y,s=38,c=c,marker=mk)
        ax.text(.035,y,lab,va='center',color=INK,weight='bold' if i==3 else 'normal')
        vals=[f'{mde[m,k]:.2f}' for k in ('ips','dr')]+[
            f"{get(m,k,'power',True)[2]*100:.2f}%" for k in ['ips','dr']]
        vals+=[f"{float(next(r['expected_relevant'] for r in load('design') if r['mode']==m)):,.0f}"]
        for xx,lab in zip(xpos,vals):
            ax.text(xx,y,lab,va='center',ha='center',weight='bold' if i==3 else 'normal',color=INK,size=11.6)
    ax.axhline(.054,color=GRID,lw=1.)
    fig.text(.05,.067,'¹ 有效对局指至少一款候选模型出场的对局。阴影带为功效估计的 95% 模拟误差区间，竖灰条标出真实收益为 1 个百分点。',size=10.05,color=MUTED)
    fig.text(.05,.032,'分歧题按两种策略选择高价模型的概率差绝对值抽取，再加权还原全部首问。每次重抽的偏好独立，固定票数未限制推理费用。',size=10.05,color=MUTED)
    save(fig,'power')
def diagnostics():
    fig=chart('四种配对机制的偏差、方差和覆盖率',
        '每列对应一个估计量    /    横轴为真实胜率增益（百分点）    /    偏差误差线表示均值的 95% 模拟误差区间',10.4)
    for j,est in enumerate(['ips','dr']):
        for h,key in enumerate(['bias','variance','coverage']):
            ax=fig.add_axes([.094+.47*j,.586-.238*h,.395,.163]);setup(ax)
            if h==0:ax.set_title(est.upper(),weight='bold',loc='left',pad=10,size=13)
            ax.set_xlim(-.55,5.55);ax.set_xticks(range(6),[f'{t:g}' for t in ticks])
            if not j:ax.set_ylabel(['偏差（百分点）','方差（百分点²）','95% 区间覆盖率'][h],labelpad=8)
            if h==2:ax.set_xlabel('真实胜率增益（百分点）',labelpad=7)
            if h==0:
                ax.set_ylim(-.065,.065);ax.set_yticks([-.06,-.03,0,.03,.06])
                ax.axhline(0,lw=1.1,color=INK)
            if h==1:
                if j:ax.set_ylim(0,1.1);ax.set_yticks([0,.25,.5,.75,1])
                else:ax.set_ylim(0,3.55);ax.set_yticks([0,1,2,3])
            if h==2:
                ax.set_ylim(.939,.964);ax.set_yticks([.94,.945,.95,.955,.96]);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
                ax.axhline(.95,color=INK,ls='--',lw=1)
            for t,(m,l,c,mk,ls) in enumerate(styles):
                y=get(m,est,key,True)
                err=1.96*get(m,est,'bias_mc_se',True) if h==0 else None
                ax.errorbar(np.arange(6)+.18*(t-1.5),y,yerr=err,fmt=mk,ms=5.5,elinewidth=1.1,
                    color=c,mew=.65,mec='white',capsize=2)
    fig.text(.05,.019,'方差图的左右纵轴范围不同。主实验使用与模拟抽样机制一致的概率，覆盖率指每轮构造的区间包含真实收益的比例。',size=10.35,color=MUTED)
    save(fig,'diagnostics')
if __name__=='__main__':
    power()
    diagnostics()
