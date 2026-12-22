"""Draw agreement and paired changes in log loss. No user text is displayed."""
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter,MaxNLocator
from rate import OUT,AXES
from assemble import read

def plot():
    d=read(OUT/"diagnostics.json")
    a=read(OUT/"agreement.json")
    p=read(OUT/"loss.json")
    loss=p["loss"]
    keynames=dict(zip(AXES,["题面外知识","分析与推理","数学与形式推导","编程与实现","给定材料处理","讲解与受众适配","创意与文风","额外输出约束","资料检索与核实","意图理解与澄清"]))
    raw=d["single_pairs_all_rounds"]["by_axis"]
    avg=d["mean_pairs"]["by_axis"]
    keys=sorted(AXES,key=lambda k:raw[k]["qwk"],reverse=True)
    def font(size,b=False):
        return FontProperties(fname="C:/Windows/Fonts/msyh"+("bd" if b else "")+".ttc",size=size)
    ink="#142e44"
    sub="#476478"
    pale="#d9e3e6"
    paper="#fbfcfa"
    first="#ac561d"
    last="#007569"
    blue="#2559a2"
    fig=plt.figure(figsize=(13.3,7.35),facecolor=paper)
    def text(x,y,t,size=10,color=ink,b=False,**kw):
        fig.text(x,y,t,fontproperties=font(size,b),color=color,**kw)
    text(.044,.917,"200 道 Arena 首问   /   多模型取均值，能让评分和偏好预测改善多少？",18.4,ink,True)
    text(.045,.863,"3 个模型各自盲评 3 轮，每项必要性为 0 至 4 分。先逐题逐维取均值，再训练偏好预测模型。",10.6,sub)
    text(.045,.768,"评审之间的一致性",14,ink,True)
    text(.045,.72,"二次加权 κ 越接近 1，代表两个模型的评分越一致。",9.5,sub)
    text(.555,.768,"开发集 Log-loss 的变化",14,ink,True)
    text(.555,.72,f"参照为 9 次单独评分各自训练后的平均损失 {loss['single_avg']:.6f}。",9.5,sub)
    def axis(rect):
        ax=fig.add_axes(rect,facecolor=paper)
        ax.tick_params(length=0,pad=7,colors=sub,labelsize=9)
        ax.set_axisbelow(True)
        for side in ax.spines.values():side.set_visible(False)
        return ax
    left=axis([.155,.218,.278,.424])
    left.grid(axis="x",color=pale,lw=.75)
    left.set_xlim(.35,1.015)
    left.set_xticks([.4,.5,.6,.7,.8,.9,1])
    left.set_ylim(-.55,9.55)
    left.set_yticks(list(range(9,-1,-1)),[keynames[k] for k in keys],fontproperties=font(9.6),color=ink)
    left.set_xlabel("跨模型一致性 κ",fontproperties=font(10),labelpad=10,color=sub)
    for i,k in enumerate(keys):
        x,y=raw[k]["qwk"],avg[k]["qwk"]
        left.plot([x,y],[9-i]*2,color="#a9bdc8",lw=2.25,zorder=1)
        left.scatter(x,9-i,color=first,s=39,label="单次评分" if not i else None,marker="o",zorder=2)
        left.scatter(y,9-i,color=last,s=39,label="各模型先取三轮均值" if not i else None,marker="D",zorder=3,edgecolors=paper,linewidths=.55)
        left.text(1.025,9-i,f"{x:.2f} → {y:.2f}",transform=left.get_yaxis_transform(),va="center",fontsize=9,color=sub)
    left.legend(prop=font(9.3),frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.48,1.128),handlelength=1.1,columnspacing=1.2,handletextpad=.4)
    ks=["within_avg","across_avg","all_mean"]
    lab=["同一模型取 3 轮均值","3 个模型各取 1 轮均值","全部 9 份取均值"]
    right=axis([.687,.293,.207,.305])
    delta=[p["deltas"][k+" minus single_avg"] for k in ks]
    edge=max(0.1,max(abs(v)*1000 for row in delta for v in row["ci"]))*1.1
    lo=min(-edge*.25,min(row["ci"][0] for row in delta)*1100)
    hi=max(edge*.25,max(row["ci"][1] for row in delta)*1100)
    right.set_xlim(lo,hi)
    right.set_ylim(-.55,2.55)
    right.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
    right.axvline(0,ls=(0,(3,3)),color=sub,lw=1.1)
    right.grid(axis="x",color=pale,lw=.8)
    right.set_yticks([2,1,0],lab,fontproperties=font(9.35),color=ink)
    right.set_xlabel("损失差 × 1,000    ·    负值表示改善",fontproperties=font(9.6),color=sub,labelpad=10)
    text(.906,.626,"Log-loss",9.4,sub,True)
    for j,row in enumerate(delta):
        val=row["delta"]*1000
        low,high=np.array(row["ci"])*1000
        col=[blue,blue,last][j]
        right.errorbar(val,2-j,xerr=[[val-low],[high-val]],color=col,fmt="o",ms=6.5,lw=2,capsize=4,capthick=1.3)
        right.text(val,2-j+.18,f"{val:+.3f}".replace("-","−"),ha="center",fontsize=9.2,color=col,weight="bold")
        right.text(1.05,2-j,f'{loss[ks[j]]:.6f}',transform=right.get_yaxis_transform(),ha="left",va="center",fontsize=9.4,color=ink)
    text(.556,.161,f"原模型未加入评分时，Log-loss 为 {loss['shared']:.6f}。",9.5,sub)
    text(.045,.066,f"左图对所有跨模型轮次组合取平均。右图使用共同完整的 {p['complete']} 题学习评分，在 3,610 道开发题的 3,808 张人类投票上评估。",9.4,sub)
    text(.045,.03,"横线为按开发首问配对抽样的 95% 区间。模型和训练集固定，区间未计入重训、多重比较及重复使用开发集的影响。",9.4,sub)
    fig.savefig(OUT/"agreement_loss.png",dpi=145)
if __name__=="__main__":plot()
