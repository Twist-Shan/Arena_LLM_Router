"""Offline learning curves from already frozen paired predictions."""
import json,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
from score import BASE as out
def read(name):return json.loads((out/(name+".json")).read_text())
p=read("proxy")
d=read("direct")
x=[100,250,500,750,1000]
z=[100,500,1000]
r=d["resampled_training"]
names=["N","NxD","N_D"]
with (out/"learning_curve.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    w=csv.writer(stream)
    w.writerow(["evaluation","training_prompts","dev_prompts","dev_votes","N","N_times_D","N_concat_D","reference"])
    for size in x:
        w.writerow(["direct_nested",size,300,324,*[d["loss"][f"{k}_{size}"] for k in names],d["loss"]["global"]])
        w.writerow(["direct_30_subset_mean",size,300,324,*[r[f"{k}_{size}"]["mean"] for k in names],d["loss"]["global"]])
    for size in z:
        for mode,ref in [("solo","global_bt"),("aug","structure"),("shared","shared")]:
            w.writerow(["inferred_"+mode,size,3610,3808,*[p["loss"].get(f"{mode}_{k}_{size}","") for k in names],p["loss"][ref]])
def font(size,bold=False):
    return FontProperties(fname="C:/Windows/Fonts/msyh"+("bd" if bold else "")+".ttc",size=size)
ink="#142e39";sub="#506672";green="#007866";blue="#3454AA";red="#C05027";paper="#f9faf8"
fig=plt.figure(figsize=(12.8,6.15),facecolor=paper)
txt=lambda x,y,s,sz=10,clr=ink,b=False: fig.text(x,y,s,fontproperties=font(sz,b),color=clr)
txt(.045,.902,"扩大直接标注规模，能降低多少 Log-loss？",20,ink,True)
txt(.047,.846,"每点表示同一批留出投票上的平均对数损失，越低越好。两个面板使用不同的验证样本，数值仅在面板内比较。",10,sub)
def frame(left,width,t,limits,ticks):
    ax=fig.add_axes([left,.235,width,.412],facecolor=paper)
    ax.set_ylim(limits);ax.set_xlim(55,1050)
    ax.set_xticks(t);ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    ax.tick_params(axis="both",length=0,pad=7,labelsize=9,colors=sub)
    ax.grid(axis="y",lw=.8,color="#dce3e4")
    for s in ax.spines.values():s.set_visible(False)
    ax.set_xlabel("直接标注的训练首问数",fontproperties=font(10),labelpad=10,color=sub)
    return ax
txt(.047,.762,"01   直接使用评分预测胜负",13.2,ink,True)
txt(.047,.716,"固定 300 题、324 票，取 30 次训练子集的平均损失",9.6,sub)
txt(.550,.762,"02   将推算评分加入原有模型",13.2,ink,True)
txt(.550,.716,"固定 3,610 题、3,808 票，原模型加 20 维拼接向量",9.6,sub)
ax=frame(.099,.37,x,(.607,.6155),[.607,.609,.611,.613,.615])
for k,col,lab,mark,style in zip(names,[blue,green,red],["必要性","逐维相乘","分开拼接"],["s","o","^"],["--","-","-."]):
    vals=[r[f"{k}_{size}"]["mean"] for size in x]
    ax.plot(x,vals,marker=mark,lw=2,ms=5,color=col,ls=style,label=lab)
ax.legend(loc="upper left",ncol=3,frameon=False,prop=font(9),bbox_to_anchor=(-.02,1.104),columnspacing=1.4,handlelength=2,handletextpad=.5)
ax=frame(.599,.37,z,(.6352,.63795),[.6355,.636,.6365,.637,.6375])
v=p["loss"]["shared"]
ax.axhline(v,color=sub,lw=1.4,ls=(0,(4,3)))
ax.text(990,v+.00007,f"原模型  {v:.6f}",ha="right",va="bottom",fontproperties=font(9),color=sub)
vals=[p["loss"][f"shared_N_D_{size}"] for size in z]
ax.plot(z,vals,marker="o",color=red,lw=2.2,ms=6)
for size,val in zip(z,vals):
    ax.annotate(f"{val:.6f}",(size,val),xytext=({100:0,500:7,1000:0}[size],10),textcoords="offset points",ha={100:"left",500:"left",1000:"right"}[size],color=red,fontsize=10,weight="bold",bbox=dict(facecolor=paper,edgecolor="none",pad=.45))
txt(.047,.059,"标注来自一次 AI 评审。右图各组共享 31,456 张 Arena 训练票。500 到 1,000 题的差值为 +0.000090，95% 区间为 [−0.000597, +0.000791]。",9.3,sub)
fig.savefig(out/"learning_curve.png",dpi=145)
