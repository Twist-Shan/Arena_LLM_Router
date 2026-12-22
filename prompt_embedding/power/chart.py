"""Power and sensitivity figures from the aggregate Monte Carlo summaries."""
import sys,csv,logging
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
OUT=ROOT/'local/power'
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
ink='#132d43';muted='#506879';grid='#dce5ea'
ips,dr='#bd5619','#006f69'
colors={'ips':ips,'dr':dr}
marks={'ips':'^','dr':'o'}
T=[0.,.5,1.,2.,3.,5.]
mpl.rcParams.update({'font.family':chinese_font(),'font.size':11,'pdf.fonttype':42,
        'text.color':ink,'axes.labelcolor':muted,'axes.unicode_minus':False,
        'ytick.color':muted,'xtick.color':muted,'axes.axisbelow':True,
        'xtick.major.size':0,'ytick.major.size':0,
        **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
rows=load('summary')
def data(method,key,mode='context',cap=5,short=False):
    keep=[r for r in rows if r['method']==method and r['scenario']==mode and int(r['cap'])==cap
                     and (not short or float(r['target']) in T)]
    return np.array([float(r[key]) for r in keep])
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
def style(ax):
    ax.grid(axis='y',color=grid,lw=.8)
    ax.tick_params(labelsize=10,pad=6)
def header(fig,title,sub):
    fig.text(.054,.925,title,weight='bold',size=20)
    fig.text(.055,.88,sub,color=muted,size=11)
    fig.legend(handles=[Line2D([],[],lw=2,color=c,marker=marks[m],ms=6,label=m.upper())
                       for m,c in colors.items()],loc='upper right',bbox_to_anchor=(.96,.957),ncol=2,
                       columnspacing=1.5,frameon=False,fontsize=12)
def main():
    fig=plt.figure(figsize=(12.6,9.55))
    header(fig,'现有 Arena 数据能检出多大的路由收益？',
          '每千次 5 美元    /    9,200 道首问，9,362 张偏好票    /    固定十维分配规则和模型比例    /    每档模拟 10,000 次')
    ax=fig.add_axes([.092,.495,.524,.314])
    style(ax)
    ax.set_ylim(0,1.035);ax.set_xlim(-.09,6.07)
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks([0,.5,1,2,3,4,5,6],['0','0.5','1','2','3','4','5','6'])
    ax.set_xlabel('个性化分配相对随机分配的真实胜率增益（百分点）',labelpad=7)
    ax.set_ylabel('双侧检验拒绝率',labelpad=8)
    ax.axhline(.8,color=muted,ls=(0,(4,3)),lw=1.1)
    for m,c in colors.items():
        x=data(m,'target');y=data(m,'power')
        keep=np.isin(x,T)
        z=float(next(r['threshold'] for r in load('mde') if r['method']==m and r['scenario']=='context'))
        ax.fill_between(x,data(m,'mc_power_lo'),data(m,'mc_power_hi'),color=c,alpha=.15,edgecolor='none')
        ax.plot(x,y,color=c,lw=2.4)
        ax.scatter(x[keep],y[keep],color=c,marker=marks[m],s=52,edgecolor='white',lw=.9,zorder=4)
        ax.vlines(z,0,.8,color=c,ls=(0,(3,3)),lw=1.3)
        ax.scatter([z],[.8],s=48,color=c,edgecolor='white',zorder=5)
        ax.text(z+.10,.71,f'{z:.2f}',color=c,size=13,weight='bold',
                bbox=dict(facecolor='white',alpha=.92,pad=.6,edgecolor='none'))
    ax.text(.10,.83,'80% 检出率',color=muted,weight='bold',size=10)
    tab=fig.add_axes([.664,.483,.288,.345])
    tab.set_xlim(0,1);tab.set_ylim(0,1);tab.axis('off')
    tab.text(.01,.962,'六档真实收益的检验结果',weight='bold',size=12.5)
    for ii,(x,l,c) in enumerate(zip([.018,.61,.94],['增益（百分点）','IPS','DR'],[muted,ips,dr])):
        tab.text(x,.824,l,ha='left' if ii==0 else 'right',weight='bold',color=c,size=10.6)
    tab.axhline(.782,color=grid)
    for j,t in enumerate(T):
        y=.70-j*.118
        if j in [2,3]:tab.axhspan(y-.055,y+.055,color='#eef5f5',lw=0)
        tab.text(.022,y,('0  误报率' if not t else f'+{t:g}'),va='center',size=11)
        for x,m in zip([.61,.94],colors):
            p=data(m,'power',short=True)[j]
            tab.text(x,y,f'{p*100:.2f}%',va='center',ha='right',color=colors[m],size=11.3,weight='bold')
    tab.axhline(.043,color=grid)
    specs=[('bias','偏差（百分点）',(-.066,.066),[-.06,-.03,0,.03,.06]),
        ('variance','方差（百分点²）',(0,3.36),[0,1,2,3]),('coverage','95% 区间覆盖率',(.928,.973),[.93,.94,.95,.96,.97])]
    for i,(key,lab,lim,ticks) in enumerate(specs):
        bx=fig.add_axes([.086+.308*i,.162,.243,.182]);style(bx)
        bx.set_title(lab,loc='left',pad=12,weight='bold',size=11.6)
        bx.set_ylim(lim);bx.set_yticks(ticks);bx.set_xlim(-.44,5.44)
        bx.set_xticks(range(6),[f'{t:g}' for t in T])
        bx.set_xlabel('真实增益（百分点）',labelpad=7)
        if i==2:bx.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        if i!=1:bx.axhline([0,0,.95][i],ls=(0,(4,3)),lw=1.1,color=muted)
        for j,(m,c) in enumerate(colors.items()):
            v=data(m,key,short=True)
            err=1.96*data(m,'mc_bias_se',short=True) if i==0 else None
            bx.errorbar(np.arange(6)+(j-.5)*.22,v,yerr=err,fmt=marks[m],ms=6.6,color=c,
                       elinewidth=1.25,capsize=2.6,mew=.85,mec='white')
    fig.text(.054,.061,'按五折估计的条件概率重抽对局。每次按首问配对重抽 3,000 次，并按原配额重新排序。双侧 95% 区间排除零记为拒绝。',color=muted,size=10.05)
    fig.text(.054,.029,'上图竖虚线为 80% 检出门槛。曲线阴影和偏差误差线表示模拟误差的 95% 区间。主实验设评估时使用的配对概率正确。',color=muted,size=10.05)
    save(fig,'power')
if __name__=='__main__':main()
