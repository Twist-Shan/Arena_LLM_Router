"""Two levels of evidence. This figure draws only on the local evaluation report."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel5000.plot import INK,DIM,GRID,PAIR,RANK,RAW,chinese_font
OUT=ROOT/"local"/"personalization"

def plot():
    doc=json.loads((OUT/"report.json").read_text(encoding="utf8"))
    obs,policy=doc["heldout"],doc["policy"]
    a=obs["all"];s=doc["same_pair_shuffle"]
    fig=plt.figure(figsize=(12.6,6.15),facecolor="white")
    font=chinese_font()
    def label(x,y,t,size=10,c=INK,bold=False,ha="left"):
        fig.text(x,y,t,family=font,ha=ha,va="center",fontsize=size,color=c,weight="bold" if bold else "normal")
    def box(x,y,w,h,c):
        fig.add_artist(plt.Rectangle((x,y),w,h,transform=fig.transFigure,fc=c,ec="none",zorder=-1))
    label(.036,.928,"题面能帮助预测人类偏好，选模收益仍缺少直接验证",18,INK,True)
    label(.037,.854,"Arena 开发集     /     "+f"{a['tickets']:,} 张人类投票     /     {policy['prompts']:,} 道首问     /     " + "训练集全局第一为 Gemini 2.5 Pro",10.9,DIM)
    box(.036,.793,.928,.002,GRID)
    label(.036,.722,"给定对战双方，能否选出人类偏好的一方？",12,INK,True)
    label(.548,.722,"从 52 款模型中选一款，谁被选中？",12,INK,True)
    label(.036,.639,"二选一准确率变化",10.5,DIM)
    label(.487,.639,f"{a['accuracy_delta']*100:+.2f} 个百分点",12,RANK,True,"right")
    for j,(k,t) in enumerate([("全局排名","before_accuracy"),("个性化路由","after_accuracy")]):
        y=.555-j*.078
        c=PAIR if j==0 else RANK
        label(.037,y,k,10.5,c,True)
        box(.145,y-.014,.242,.028,"#edf2f5")
        box(.145,y-.014,.242*a[t],.028,c)
        label(.487,y,f"{a[t]:.2%}",11.5,c,True,"right")
    label(.037,.386,f"准确率差的配对 95% 区间为 [{a['accuracy_ci'][0]*100:+.2f}, {a['accuracy_ci'][1]*100:+.2f}] 个百分点。",9.5,DIM)
    label(.037,.320,f"Log-loss 从 {a['before_loss']:.6f} 降至 {a['after_loss']:.6f}。",10,INK)
    groups=[("Gemini 2.5 Pro 正式版",policy["global_selection"],PAIR),
            ("Gemini 2.5 Pro 两个预览版",policy["preview_switches"],RANK),
            ("其他模型",policy["prompts"]-policy["same_line"],RAW)]
    x=.548
    for i,(k,n,c) in enumerate(groups):
        w=.415*n/policy["prompts"]
        box(x,.611,w-.0015,.039,c);x+=w
        y=.542-i*.076
        box(.548,y-.008,.008,.016,c)
        label(.568,y,k,10.1,c,True)
        label(.898,y,f"{n:,} 题",10.4,INK,False,"right")
        label(.963,y,f"{n/policy['prompts']:.1%}",10.4,INK,True,"right")
    label(.548,.316,"只合并这三个版本计数，另选其他模型的比例为 11.36%。",9.5,DIM)
    box(.035,.056,.93,.196,"#eff5f7")
    label(.051,.192,"52 选 1 的直接证据",10.8,INK,True)
    label(.265,.192,f"改选 {policy['router']['changed']} 题中，仅 {policy['direct_votes']} 题有直接对战票，两票均选择了全局第一。",10.3,INK)
    label(.051,.115,"路由器自身的估计",10.8,INK,True)
    label(.265,.115,f"对其余 51 款的平均预测胜率从 {policy['baseline']['average_win']:.2%} 升至 {policy['router']['average_win']:.2%}。同一模型负责选取和评分，估计可能偏高。",10.3,INK)
    fig.savefig(OUT/"summary.png",dpi=145)
    plt.close(fig)
if __name__=="__main__":plot()
