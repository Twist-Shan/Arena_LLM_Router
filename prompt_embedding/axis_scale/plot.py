"""Compact deployment overview based on verified development summaries."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import INK,DIM,GRID,PAIR,RANK,RAW,chinese_font
OUT=ROOT/"local"/"axis_scale"
def plot():
    d=json.loads((OUT/"report.json").read_text(encoding="utf8"))
    audit=json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    delta=d["comparisons"]["combined minus scalar"]
    switches=d["routing"]["combined minus scalar"]
    with (OUT/"margin.csv").open(encoding="utf-8-sig") as f:bins=list(csv.DictReader(f))
    font=chinese_font()
    fig=plt.figure(figsize=(13.2,6.35),facecolor="white")
    def text(x,y,msg,size=10,c=INK,bold=False,ha="left"):
        fig.text(x,y,msg,family=font,ha=ha,va="center",fontsize=size,color=c,weight="bold" if bold else "normal")
    def rule(x1,x2,y):
        fig.add_artist(plt.Line2D([x1,x2],[y,y],transform=fig.transFigure,color=GRID,lw=.85))
    text(.035,.929,"逐维区分度对胜率预测和路由的影响",18,INK,True)
    text(.035,.856,"Arena 开发集     /     3,610 道首问     /     3,808 张偏好票     /     52 个候选模型",10.3,DIM)
    text(.966,.914,f"首选改变 {switches['top1_changed']} 题，约 {switches['fraction']:.2%}",14,RANK,True,"right")
    rule(.035,.965,.798)
    text(.035,.727,"开发集 Log-loss",13.5,INK,True)
    text(.495,.727,"越低越好",9.8,DIM,False,"right")
    text(.539,.727,"原来前两名越接近，越容易改选",13.5,INK,True)
    for x,s,ha in [(.035,"预测方式","left"),(.362,"Log-loss","right"),(.495,"改选数","right"),
                   (.539,"原胜率差（百分点）","left"),(.796,"改选比例","center"),(.965,"改选 / 题数","right")]:
        text(x,.642,s,9.3,DIM,True,ha)
    for j,(name,k) in enumerate([("全量 Raw Mean","raw"),("整体区分度（上轮）","scalar"),
                                 ("仅逐维区分度","axis"),("整体 + 逐维区分度","combined"),("整体 + 固定逐维权重","fixed")]):
        y=.558-j*.084
        c=RANK if k=="combined" else PAIR if k=="scalar" else INK
        ct="参照" if k=="scalar" else str(d["routing"][k+" minus scalar"]["top1_changed"])
        text(.035,y,name,10.3,c,k=="combined")
        text(.362,y,f"{d['metrics'][k]['nll']:.6f}",10.8,c,k=="combined","right")
        text(.495,y,ct,10.5,c,k=="combined","right")
        if j<4:rule(.035,.495,y-.042)
    for j,v in enumerate(bins):
        y=.562-j*.069
        lo=float(v["min_pp"]);hi=float(v["max_pp_exclusive"])
        label=f"[{lo:g}, {hi:g})" if np.isfinite(hi) else f"≥ {lo:g}"
        text(.54,y,label,10)
        rate=float(v["rate"])
        color=RANK if j<3 else PAIR
        start=.692
        width=.149*rate/.50
        fig.add_artist(plt.Rectangle((start,y-.012),width,.024,transform=fig.transFigure,fc=color,ec="none"))
        text(start+width+.005,y,f"{rate:.1%}",9.5,color,True)
        text(.965,y,f"{int(v['changed']):,} / {int(v['prompts']):,}",9.5,INK,False,"right")
    rule(.035,.965,.155)
    text(.035,.098,"与上轮相比，整体加逐维方案的损失变化为 "+f"{delta['delta']:+.6f}，配对 95% 区间为 [{delta['ci'][0]:+.6f}, {delta['ci'][1]:+.6f}]。",10,INK)
    text(.035,.046,"右图按上轮前两名的平均预测胜率差分组，比较加入逐维区分度前后的选择。改选题中有 "+str(audit["direct"])+" 条新旧首选的直接对战记录。",9.2,DIM)
    fig.savefig(OUT/"comparison.png",dpi=155)
    plt.close(fig)

if __name__=="__main__":plot()
