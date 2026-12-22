"""Probability calibration and paired development loss differences. No prompts or network."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import INK, DIM, GRID, PAIR, RANK, RAW, chinese_font
OUT=ROOT/"local"/"discrimination"

def plot():
    d=json.loads((OUT/"report.json").read_text(encoding="utf8"))
    m=d["metrics"]
    with np.load(OUT/"dev.npz") as f:
        _,ix=np.unique(f["dev_ids"],return_index=True)
        a=f["scale_prompt"][ix]
    assert len(a)==3610
    q=np.quantile(a,[.05,.50,.95])
    fig=plt.figure(figsize=(12.3,5.1),facecolor="white")
    font=chinese_font()
    def label(x,y,t,size=10,color=INK,weight="normal",align="left"):
        fig.text(x,y,t,family=font,fontsize=size,color=color,ha=align,va="center",weight=weight)
    label(.037,.922,"区分度如何改变偏好预测",18,INK,"bold")
    label(.037,.84,"29,951 道训练首问    /    3,610 道开发首问    /    3,808 张开发票",10.5,DIM)
    label(.962,.914,"开发集 Log-loss 越低越好",10,DIM,align="right")
    fig.add_artist(plt.Line2D([.037,.962],[.79,.79],color=GRID,lw=1,transform=fig.transFigure))
    label(.037,.726,"原胜率为 70% 时，各题会变为多少？",12.5,INK,"bold")
    label(.037,.655,"用开发题区分度的三个百分位作示例",9.7,DIM)
    for i,(v,k) in enumerate(zip(q,["第 5 百分位","中位数","第 95 百分位"])):
        y=.52-i*.14
        label(.037,y,k,10,DIM)
        label(.170,y,f"a = {v:.3f}",11,PAIR,"bold")
        label(.285,y,f"{expit(logit(.7)*v):.2%}",12,INK,"bold")
    label(.415,.726,"相对原模型的 Log-loss 变化（× 1,000）",12.5,INK,"bold")
    label(.415,.655,"估计值及配对 95% 区间，负值表示改善",9.7,DIM)
    ax=fig.add_axes([.662,.171,.29,.42])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=9,colors=DIM)
    ax.set_ylim(-.5,2.5)
    ax.set_yticks([])
    ax.axvline(0,color=DIM,ls=(0,(4,3)),lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=GRID,lw=.75)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    edge=.01
    for i,(k,name,c) in enumerate([("current","原模型",DIM),("constant","统一系数",PAIR),("prompt","按题调整",RANK)]):
        label(.415,.52-i*.14,name,10.4,c,"bold")
        label(.547,.52-i*.14,f"{m[k]['log_loss']:.6f}",10.5,c,"bold")
        if not i:continue
        info=d["comparison"][k+" minus current"]
        diff=1000*info["delta"]
        low,hi=1000*np.array(info["ci"])
        edge=max(edge,abs(low),abs(hi))
        ax.hlines(2-i,low,hi,color=c,lw=2.)
        ax.vlines([low,hi],2-i-.06,2-i+.06,color=c,lw=1.2)
        ax.scatter(diff,2-i,color=c,s=60,edgecolors="white",zorder=4)
    ax.set_xlim(-1.1*edge,1.1*edge)
    ax.scatter(0,2,color=DIM,s=30,zorder=3)
    label(.037,.063,"示例固定原胜率，使用各题学到的系数换算。右侧按开发首问配对重抽样 3,000 次。",9.3,DIM)
    fig.savefig(OUT/"discrimination.png",dpi=145)
    plt.close(fig)
if __name__=="__main__":plot()
