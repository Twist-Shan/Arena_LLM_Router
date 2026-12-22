"""Render only aggregate estimates and uncertainty. The lower panels never select a best cap."""
import logging,sys,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
OUT=ROOT/'local/representations'
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
INK='#152e42';MUTED='#4a6376';GRAY='#435462';BLUE='#2b5eb9';ORANGE='#be531b';TEAL='#007866'
styles=[('random','随机分配',GRAY,''),('ten','十维需求',BLUE,'o'),
        ('semantic','全文语义  ·  384 维',ORANGE,'^'),('concat','拼接  ·  394 维',TEAL,'s')]
caps=[.25,.5,1,2,3,5,7,10,12,16]
mpl.rcParams.update({'font.family':chinese_font(),'font.size':10.8,'pdf.fonttype':42,
        'text.color':INK,'axes.labelcolor':MUTED,'axes.unicode_minus':False,'ytick.color':MUTED,
        'xtick.color':MUTED,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
        **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
front=load('pareto')
gaps=[r for r in load('contrasts') if r['family']=='primary']
def series(est,name,ref=None,short=False):
    data=front if ref is None else gaps
    keep=[r for r in data if r['method']==name and r['estimator']==est and r.get('baseline')==ref
                  and (not short or float(r['budget']) in caps)]
    key='value' if ref is None else 'change_pp'
    a=np.asarray([[float(r[t]) for t in ('budget',key,'low','high')] for r in keep]).T
    assert (np.diff(a[0])>0).all()
    if ref is None:a[1:]*=100
    return a
def header(fig,title,sub):
    fig.text(.052,.932,title,size=20,weight='bold')
    fig.text(.053,.885,sub,color=MUTED,size=11.25)
    fig.text(.948,.938,'ARENA     /     五折交叉拟合',color=TEAL,weight='bold',ha='right',size=10.5)
def axis(ax,log=True):
    ax.grid(axis='y',lw=.8,color='#d9e3e9')
    ax.tick_params(labelsize=10,pad=5)
    if log:
        ax.set_xscale('log')
        ax.set_xlim(.205,16.35)
        ticks=[.25,.5,1,2,3,5,7,10,16]
        ax.set_xticks(ticks,[f'{t:g}' for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(5,ls=(0,(3,3)),lw=1,color='#98acbc',zorder=1)
def save(fig,file):
    for ext in ('png','pdf'):fig.savefig(OUT/(file+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
def label(est):
    return 'IPS    逆概率加权' if est=='ips' else 'DR    双重稳健估计'
def frontier():
    fig=plt.figure(figsize=(12.6,9.55))
    header(fig,'固定模型调用比例，换用哪种题面表示更好？',
       '统一用 Log-loss 训练    /    25 款同期模型    /    9,200 道首问    /    9,362 张偏好票')
    fig.legend(handles=[Line2D([],[],lw=2,color=c,ls='--' if not mk else '-',marker=mk,ms=6,label=lab)
               for _,lab,c,mk in styles],loc='upper center',bbox_to_anchor=(.5,.86),
               ncol=4,frameon=False,handlelength=2.6,columnspacing=2.6,fontsize=11)
    for j,est in enumerate(('ips','dr')):
        left=.082+j*.474
        ax=fig.add_axes([left,.50,.402,.25]);axis(ax)
        ax.set_title(label(est),loc='left',pad=11,size=13,weight='bold')
        ax.set_ylim(41,88)
        ticks=[45,55,65,75,85]
        ax.set_yticks(ticks,[str(t)+'%' for t in ticks])
        if j==0:ax.set_ylabel('预算内最高估计胜率',labelpad=8)
        for m,lab,col,mk in styles[1:]+styles[:1]:
            x,y,l,u=series(est,m)
            assert l.min()>=41 and u.max()<=88
            ax.fill_between(x,l,u,color=col,step='post',alpha=.064,edgecolor='none')
            ax.step(x,y,color=col,where='post',lw=1.7,ls='-' if mk else (0,(3,2.3)))
        ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=7)
        bx=fig.add_axes([left,.16,.402,.204]);axis(bx,False)
        bx.set_title('同一预算与调用比例下，相对随机分配的增益',loc='left',pad=10,size=11.6,weight='bold')
        bx.axhline(0,color=INK,lw=1)
        bx.axvspan(4.54,5.46,facecolor='#ebf1f5',zorder=-1)
        if not j:bx.set_ylabel('胜率差（百分点）',labelpad=9)
        bx.set_ylim(-7.3,7.4)
        bx.set_yticks([-6,-4,-2,0,2,4,6])
        bx.set_xlim(-.55,len(caps)-.45)
        bx.set_xticks(range(len(caps)),[f'{c:g}' for c in caps])
        bx.set_xlabel('预算上限（美元 / 千次请求）',labelpad=7)
        for t,(m,lab,col,mk) in enumerate(styles[1:]):
            x,y,l,u=series(est,m,'random',True)
            assert l.min()>-7.3 and u.max()<7.4
            np.testing.assert_array_equal(x,caps)
            bx.errorbar(np.arange(len(x))+(t-1)*.225,y,yerr=[y-l,u-y],color=col,fmt=mk,
                  ms=5.4,ecolor=col,elinewidth=1.25,capsize=2.5,mew=.9,mec='white',zorder=4)
    fig.text(.053,.058,'上排为经验 Pareto 前沿，可沿用低预算策略，阴影为 95% 同时置信带。下排按相同配额逐题作差，误差线为逐点 95% 区间。',color=MUTED,size=10.15)
    fig.text(.053,.026,'虚线和灰色列标出每千次 5 美元。每折内按首问配对重抽 3,000 次，每次重新排序分配。费用按历史单价和平均可见长度估计。',color=MUTED,size=10.05)
    save(fig,'frontier')
def comparisons():
    fig=plt.figure(figsize=(12.6,9.75))
    header(fig,'加入全文语义后，同预算下的胜率变了多少？',
       '每行直接比较两种分配，正值表示前一种更好。竖虚线为每千次 5 美元，阴影为配对差值的逐点 95% 区间。')
    rows=[('semantic','ten','全文语义 − 十维需求',ORANGE),('concat','ten','拼接 − 十维需求',TEAL),
          ('concat','semantic','拼接 − 全文语义',BLUE)]
    for c,est in enumerate(('ips','dr')):
        for j,(m,ref,lab,col) in enumerate(rows):
            ax=fig.add_axes([.082+c*.474,.626-j*.249,.402,.166]);axis(ax)
            if not j:ax.set_title(label(est),loc='left',weight='bold',size=13,pad=16)
            ax.set_ylim(*[(-12.5,12.5),(-8,8)][c])
            ax.set_yticks(np.arange(-2,3)*[5,3][c])
            ax.axhline(0,color=INK,lw=1.)
            if not c:ax.set_ylabel('胜率差（百分点）',labelpad=8)
            if j==2:ax.set_xlabel('预算上限（美元 / 千次请求，对数刻度）',labelpad=8)
            x,y,l,u=series(est,m,ref)
            assert l.min()>=ax.get_ylim()[0] and u.max()<=ax.get_ylim()[1]
            ax.fill_between(x,l,u,alpha=.135,color=col,edgecolor='none')
            ax.plot(x,y,lw=1.6,color=col)
            v=np.flatnonzero(x==5.)[0]
            ax.scatter([5],[y[v]],s=31,color=col,edgecolor='white',lw=.8,zorder=4)
            ax.text(.018,.944,lab,transform=ax.transAxes,color=col,weight='bold',size=10.2,va='top',
                bbox=dict(facecolor='white',alpha=.9,pad=.55,edgecolor='none'))
    assert all(float(t['simultaneous_lo'])<=0<=float(t['simultaneous_hi']) for t in gaps)
    fig.text(.053,.028,'左右两列的纵轴范围不同。对 214 档预算、六组策略差值和两种估计量联合校正后，所有 95% 同时区间均包含零。',size=10.4,color=MUTED)
    save(fig,'differences')
if __name__=='__main__':
    frontier()
    comparisons()
