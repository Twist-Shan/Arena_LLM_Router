"""Draw the predicted frontiers and a separate observed binary-choice audit."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import chinese_font
OUT = ROOT / 'local' / 'cost_frontier'
INK, DIM, GRID = '#152e44', '#496277', '#dbe4eb'
GREEN, BLUE, ORANGE = '#007667', '#3263ae', '#b55419'
plt.rcParams.update({'font.family':chinese_font(), 'pdf.fonttype':42,
    'axes.unicode_minus':False, 'font.size':11, 'text.color':INK, 'axes.labelcolor':DIM,
    'xtick.color':DIM,'ytick.color':DIM, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.spines.left':False, 'axes.spines.bottom':False, 'mathtext.default':'regular',
    'axes.axisbelow':True, 'xtick.major.size':0, 'ytick.major.size':0})


def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def curve():
    info = json.loads((OUT/'results.json').read_text(encoding='utf8'))['main']
    data = np.loadtxt(OUT/'main_knots.csv', skiprows=1, delimiter=',')
    x, f, r, p, d = np.vstack([data, [18,*data[-1,1:]]]).T
    f,r,p = 100*f,100*r,100*p
    fig = plt.figure(figsize=(11.3,8.1))
    a = fig.add_axes([.084,.452,.872,.344])
    g = fig.add_axes([.084,.154,.872,.195])
    fig.text(.057,.929,'同样的预算，按题选模型能多赢多少？',size=21,weight='bold')
    fig.text(.058,.879,'3,610 道开发首问  /  39 款可选模型  /  对其余 51 个对手的平均预测胜率',size=11.4,color=DIM)
    fig.text(.948,.934,'ARENA    /    路由模拟',size=10,color=GREEN,weight='bold',ha='right')
    ticks = [.08,.1,.15,.2,.3,.5,1,2,3,5,8,10,16]
    for ax in (a,g):
        ax.set_xscale('log')
        ax.set_xlim(x[0],18)
        ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(pad=7,labelsize=10.5)
        ax.grid(axis='y', color=GRID,linewidth=.8)
        for b in (1,5,10):
            ax.axvline(b, ls=(0,(3,3)),lw=.95,color='#b8c9d4',zorder=0)
    a.tick_params(labelbottom=False)
    a.set_ylim(29,74.5)
    a.set_yticks(np.arange(30,75,10),[str(v)+'%' for v in range(30,75,10)])
    a.set_title('平均预测胜率',loc='left',weight='bold',pad=10,size=12)
    a.fill_between(x,r,p,color='#d6eee9',zorder=1)
    a.step(x,f,where='post',lw=1.9,color=ORANGE,zorder=2)
    jumps = np.r_[0,np.where(np.diff(f)>1e-6)[0]+1]
    a.scatter(x[jumps],f[jumps],s=27,color=ORANGE,zorder=3,edgecolor='white',lw=.7)
    a.plot(x,r,color=BLUE,lw=2.15,ls=(0,(4,1.7)),zorder=3)
    a.plot(x,p,color=GREEN,lw=2.5,zorder=4)
    for x1, y1, label in [(.113,32.9,'Small 3.1'),(.186,43.2,'Small 3.2'),
                         (.296,50.85,'Gemma 3'),(.94,53.65,'Qwen3 · 非思考'),
                         (3.75,58.85,'DeepSeek R1'),(11.3,60.85,'o3')]:
        a.text(x1,y1,label,ha='center',fontsize=9,color=ORANGE,
               bbox=dict(facecolor='white',edgecolor='none',alpha=.89,pad=.3))
    a.annotate('Gemini 2.5 Pro', xy=(16.6,100*info['fixed_target']),xytext=(16.6,55.2),
               arrowprops=dict(arrowstyle='-',color=ORANGE,lw=.85,shrinkA=4,shrinkB=5,
                               connectionstyle='angle,angleA=0,angleB=90,rad=4'),
               ha='right',color=ORANGE,fontsize=9)
    a.legend(handles=[Line2D([],[],color=c,lw=2.3,ls=ls,label=t)
        for c,ls,t in [(ORANGE,'-','固定单模型'),(BLUE,(0,(4,1.7)),'最优随机混合'),(GREEN,'-','个性化路由')]],
        loc='lower right',bbox_to_anchor=(1.0,1.003),ncol=3,handlelength=2.3,columnspacing=1.55,
        frameon=False,borderaxespad=0.,fontsize=10.5)
    g.set_title('个性化路由比最优随机混合高多少（百分点）',loc='left',weight='bold',pad=10,size=12)
    g.fill_between(x,0,d,color='#e0f2ed')
    g.plot(x,d,color=GREEN,lw=2.4)
    g.set_ylim(0,4.5)
    g.set_yticks([0,1,2,3,4])
    g.set_xlabel('平均预算上限（美元 / 千次请求，对数刻度）',labelpad=9,size=11)
    for b,offset in [(1,0),(5,0),(10,0),(16,0)]:
        val = np.interp(b,x,d)
        g.scatter(b,val,c=GREEN,s=34,zorder=3,edgecolor='white',lw=.9)
        g.annotate(f'+{val:.2f}',(b,val),xytext=(offset,8),textcoords='offset points',ha='center',
                   weight='bold',size=10.5,color=GREEN)
    fig.text(.058,.039,'历史费率 × 训练集平均输入及各模型可见输出长度。未计隐藏推理与路由开销。选模和评分使用同一预测器，实际增益待验证。',
             size=9.6,color=DIM)
    for ext in ('png','pdf'):
        fig.savefig(OUT/('frontier.'+ext),dpi=155,facecolor='white')
    plt.close(fig)


def audit():
    data = rows('human')
    b,v,lo,hi,forecast = np.array([[float(r[k]) for k in
        ('budget','gain_pp','low_pp','high_pp','self_predicted_pp')] for r in data]).T
    fig = plt.figure(figsize=(10.2,4.9))
    a = fig.add_axes([.102,.231,.832,.517])
    fig.text(.058,.887,'限定为真实对战双方后，投票能验证多少增益？',fontsize=18,weight='bold')
    fig.text(.06,.813,'2,440 张开发票  /  相同平均预算  /  相对只看对战双方实力的策略，选中人类赢家的概率变化',color=DIM)
    a.grid(axis='y',color=GRID,linewidth=.8)
    a.axhline(0,color=INK,lw=1.)
    pos = np.arange(len(b))
    a.errorbar(pos-.065,v,yerr=[v-lo,hi-v],fmt='o',color=GREEN,lw=1.6,ms=7,capsize=5,zorder=4)
    a.plot(pos+.065,forecast,'D',color=ORANGE,ms=6)
    a.set_ylim(-1.55,2.85)
    a.set_xlim(-.5,4.6)
    a.set_yticks([-1,0,1,2])
    a.set_xticks(pos,[f'{t:g}' for t in b])
    a.set_ylabel('准确率差（百分点）',labelpad=10)
    a.set_xlabel('平均预算上限（美元 / 千次请求）',labelpad=9)
    a.tick_params(pad=6)
    for i,z in enumerate(v):
        a.text(i+.075,z-.27 if z<.4 else z-.12,f'{z:+.2f}',color=GREEN,va='top',ha='left',weight='bold',fontsize=10,
               bbox=dict(facecolor='white',edgecolor='none',alpha=.95,pad=.2))
    a.legend(handles=[Line2D([],[],color=c,linestyle='',marker=mk,label=label) for c,mk,label in
        [(GREEN,'o','人类投票与 95% 区间'),(ORANGE,'D','Router 自估')]],
        loc='upper left',ncol=2,frameon=False,fontsize=10)
    fig.text(.06,.044,'按首问配对重抽样 3,000 次，每次重新分配预算。该对照只验证二选一，无法直接估计 39 选 1 的收益。',
             color=DIM,fontsize=10)
    fig.savefig(OUT/'human.png',dpi=145,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    curve()
    audit()
