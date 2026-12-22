"""Render the model matrices and checks, offline from the aggregate tables."""
import csv,sys,json,logging
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
OUT=ROOT/'local/complementarity'
ink='#112e43'; slate='#485f71'; grid='#dae3e9'; green='#006858'; orange='#a24914'; blue='#2d6197'
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
mpl.rcParams.update({'font.family':chinese_font(),'font.size':11,'pdf.fonttype':42,
    'text.color':ink,'axes.labelcolor':ink,'axes.unicode_minus':False,'ytick.color':slate,
    'xtick.color':slate,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    **{'axes.spines.'+k:False for k in ['top','bottom','left','right']}})
def read(key):
    with (OUT/(key+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(fig,key):
    for ext in ['png','pdf']:fig.savefig(OUT/(key+'.'+ext),dpi=145,facecolor='white')
    plt.close(fig)
models=read('models')
pairs=read('pairs')
short=['Nova Pro','Haiku 3.5','Sonnet 3.5','Sonnet 3.7','Sonnet 3.7 Think','Opus 4',
    'Sonnet 4','DeepSeek R1','DeepSeek V3','Gemini 2.0 Flash','Gemini 2.5 Flash','Gemini 2.5 Pro',
    'Gemma 3 27B','GPT-4.1','GPT-4.1 mini','Grok 3 mini','Llama 3.3 70B','Mistral Medium',
    'o3','o3-mini','o4-mini','Qwen3 235B','Qwen3 235B NT','Qwen3 30B','QwQ 32B']
idx={r['model']:int(r['index']) for r in models}
order=[int(r['index']) for r in models]
labels=[short[j] for j in order]
def data(key):
    val=np.full((25,25),np.nan)
    for r in pairs:
        i,j=[order.index(idx[r[z]]) for z in ['i','j']]
        val[i,j]=val[j,i]=float(r[key])
    return val
def cmap(seq):return LinearSegmentedColormap.from_list('scale',seq)
teal=cmap(['#f2f9f8','#c0e6df','#6cc6b4','#1b9485','#086058','#00393b'])
amber=cmap(['#fcf8f1','#f7dfb8','#f7bb75','#db782e','#ac400d','#6f2410'])
diverge=cmap(['#88320f','#d98050','#f8e4d3','#f9fafb','#c9e9e0','#368f83','#00473c'])
def heatmap(estimated=False):
    fig=plt.figure(figsize=(15.6,16.5))
    fig.text(.044,.960,'Arena   /   25 个模型的互补性' if not estimated else 'Arena   /   留出人类投票估计的分配收益',
             fontsize=24,weight='bold')
    fig.text(.045,.930,('十维题面评分器的五折预测，数值为平均胜率增益（百分点）。按单模型平均预测胜率从高到低排列。' if not estimated else
         '每对模型按预测相对优势分配，和本对相同调用比例的随机分配比较。两种估计量共用 9,362 张票，数值为百分点。'),color=slate,size=13)
    if not estimated:
        charts=[('cap_pp',teal,0,3.6,'右上    相同占比下，按题分配最多能多赢多少',green,[0,.9,1.8,2.7,3.6]),
                ('flip_pp',amber,0,1.6,'左下    预算不限时，相对更强单模型能多赢多少',orange,[0,.4,.8,1.2,1.6])]
        note='小于 0.05 的格子显示为圆点。深色边框标出各自最大值。右上每对模型分别选取最有利的调用占比，所需预算各不相同。'
    else:
        charts=[('dr_pp',diverge,-8,8,'右上    DR 估计',green,[-8,-4,0,4,8]),
                ('ips_pp',diverge,-12,12,'左下    IPS 估计',green,[-12,-6,0,6,12])]
        note='边框标出对 300 对模型和两种估计量同时校正后，95% 区间下界仍高于零的格子。这里的收益仅与本对同占比随机分配比较。'
    ax=fig.add_axes([.166,.146,.789,.695])
    ax.set_xlim(-.5,24.5);ax.set_ylim(24.5,-.5)
    ax.set_xticks(range(25),labels,rotation=52,ha='right',rotation_mode='anchor',size=11.1)
    ax.set_yticks(range(25),labels,size=11.1)
    ax.tick_params(pad=7)
    for a in range(25):
        ax.add_patch(Rectangle((a-.5,a-.5),1,1,facecolor='#e6ebee',edgecolor='white'))
        ax.text(a,a,'—',ha='center',va='center',size=8,color='#9aabb7')
    for h,(key,cm,v0,v1,title,color,ticks) in enumerate(charts):
        left=[.046,.537][h]
        fig.text(left,.892,title,fontsize=13.8,color=color,weight='bold')
        axc=fig.add_axes([left+.001,.870,.378,.009])
        norm=Normalize(v0,v1)
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cm),cax=axc,orientation='horizontal',ticks=ticks)
        cb.outline.set_visible(False);cb.ax.tick_params(labelsize=10,pad=2)
        z=data(key)
        sharp=data(key+'_sim_lo')>0 if estimated else z==np.nanmax(z)
        mask=np.triu(np.ones_like(z,dtype=bool),1)
        if h==1:mask=mask.T
        ax.imshow(np.where(mask,z,np.nan),cmap=cm,norm=norm,interpolation='nearest',aspect='auto')
        for i,j in zip(*np.where(mask)):
            v=z[i,j];r,g,b,_=cm(norm(v))
            fg='white' if .2126*r+.7152*g+.0722*b<.55 else ink
            txt=f'{v:.1f}' if abs(v)>=.05 else ('0' if estimated else '·')
            if txt=='·':fg='#b8a792'
            ax.text(j,i,txt,ha='center',va='center',color=fg,size=9.2 if estimated else 10.5,
                weight='bold' if sharp[i,j] else 'normal')
            if sharp[i,j]:
                ax.add_patch(Rectangle((j-.455,i-.455),.91,.91,fill=False,ec=ink,lw=2.2,zorder=5))
                ax.add_patch(Rectangle((j-.399,i-.399),.798,.798,fill=False,ec='white',lw=1.1,zorder=5))
    for v in np.arange(.5,24):
        ax.axhline(v,color='white',lw=.9);ax.axvline(v,color='white',lw=.9)
    fig.text(.045,.042,note,fontsize=11.6)
    fig.text(.045,.020,'五折交叉拟合   /   9,200 道首问   /   平均胜率以其余 24 个模型为对手   /   NT 表示关闭思考，Think 表示开启思考。',color=slate,size=10.9)
    save(fig,'human' if estimated else 'heatmap')

def evidence():
    fig=plt.figure(figsize=(13,8.05))
    fig.text(.052,.926,'预测互补性越高，留出投票中的平均分配收益越大',size=20,weight='bold')
    fig.text(.053,.873,'按十维模型预测的同占比最大增益分为五组，每组 60 对。每对模型的调用比例保持一致，只改变每道题分给谁。',size=12,color=slate)
    a=fig.add_axes([.08,.226,.434,.535])
    b=fig.add_axes([.618,.226,.341,.535])
    for ax,title in [(a,'300 对模型的预测和 DR 估计'),(b,'各组平均收益和 95% 区间')]:
        ax.set_title(title,loc='left',weight='bold',size=14,pad=16)
        ax.grid(axis='y',color=grid)
        ax.axhline(0,color=slate,lw=1)
        ax.tick_params(pad=6)
        ax.set_ylabel('平均胜率增益（百分点）',labelpad=9)
    x=np.array([float(r['cap_pp']) for r in pairs])
    y=np.array([float(r['dr_pp']) for r in pairs])
    a.scatter(x,y,s=24,color='#467699',alpha=.48,lw=0)
    a.plot([0,3.7],[0,3.7],ls='--',color=slate,lw=1.1)
    a.set(xlim=(0,3.82),ylim=(-8,8.6),xticks=np.arange(0,3.6,.5),yticks=np.arange(-8,9,2))
    for ids,name,offset in [({6,12},'Sonnet 4 + Gemma 3',(-189,-10)),({7,11},'R1 + Pro',(11,-38))]:
        p=next(t for t,r in enumerate(pairs) if {idx[r['i']],idx[r['j']]}==ids)
        label=name+f"   ({float(pairs[p]['cost_cap']):.2f} 美元)"
        a.scatter(x[p],y[p],color=orange,s=44,zorder=5)
        a.annotate(label,(x[p],y[p]),xytext=offset,textcoords='offset points',size=10,color=orange,
            bbox=dict(boxstyle='round,pad=.13',fc='white',ec='none',alpha=.87),
            arrowprops=dict(arrowstyle='-',color=orange,lw=.8))
    a.set_xlabel('预测互补性（百分点）',labelpad=8)
    a.text(.045,.937,'Spearman  0.624',transform=a.transAxes,weight='bold',size=12)
    a.text(.045,.879,'虚线表示估计与预测相同',transform=a.transAxes,size=10,color=slate)
    rows=read('groups')[:5]
    b.set(xticks=np.arange(5),xticklabels=['最低','第 2 组','第 3 组','第 4 组','最高'],ylim=(-1.25,5.85),yticks=np.arange(-1,6))
    for key,off,color,name in [('dr_pp',-.105,green,'DR'),('ips_pp',.105,blue,'IPS')]:
        def series(ext):return np.array([float(r[key+ext]) for r in rows])
        val=series('');lo=series('_lo');hi=series('_hi')
        b.errorbar(np.arange(5)+off,val,yerr=[val-lo,hi-val],fmt='o',color=color,ms=6,capsize=4,lw=1.6,label=name)
        if key=='dr_pp':
            for j,r in enumerate(val):b.text(j+off,lo[j]-.14,f'{r:+.2f}',size=10,color=color,va='top',ha='center')
    b.set_xlabel('预测互补性由低到高',labelpad=8)
    b.legend(frameon=False,loc='upper left',ncol=2,handlelength=1.1)
    fig.text(.053,.078,'最高组的 DR 平均收益比最低组高 3.50 个百分点，配对 95% 区间为 [2.62, 4.49]。每个点表示一对模型，各对共用投票。',size=11.4)
    fig.text(.053,.038,'区间由折内按首问重抽 3,000 次得到，固定训练好的模型与分组。左图标注的价格为达到该对预测最大分配收益时的每千次费用。',size=10.7,color=slate)
    save(fig,'validation')
if __name__=='__main__':
    heatmap();heatmap(True);evidence()
