"""Create the learning curves and paired intervals from the saved predictions."""
import csv,json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
from s5 import OUT

def read(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))

d=read("direct")
r=read("resample")["mean"]
p=read("proxy")["all"]
c=read("shared_curve")["all"]
names=["N","NxD","N_D"]
sizes=[100,500,1000,2000,3000,4000,5000]
with (OUT/"learning_curve.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    w=csv.writer(stream)
    w.writerow(["evaluation","training_prompts","dev_prompts","dev_votes","N","N_times_D","N_concat_D","reference"])
    def emit(label,n,loss,prefix,ref):
        w.writerow([label,n,3610,3808,*[loss[f"{prefix}{k}_{n}"] for k in names],ref])
    for n in sizes:
        emit("direct_nested",n,d["all"]["loss"],"",d["all"]["loss"]["global"])
        emit("direct_20_subset_mean",n,r,"",d["all"]["loss"]["global"])
    for n in (500,1000,5000):
        emit("inferred_shared",n,c["loss"],"shared_",c["loss"]["shared"])
    for n in (1000,5000):
        emit("matched_inferred",n,p["loss"],"matched_",d["all"]["loss"]["global"])
        for mode,ref in (("solo_","global"),("aug_","structure")):
            emit("inferred_"+mode[:-1],n,p["loss"],mode,p["loss"][ref])
        emit("direct_residual",n,d["all"]["loss"],"resid_",p["loss"]["shared"])

def font(size,b=False):
    return FontProperties(fname="C:/Windows/Fonts/msyh"+("bd" if b else "")+".ttc",size=size)
ink="#152e43"
sub="#4c6576"
paper="#fafbf9"
colors=["#1954a2","#007865","#b4521c"]
marks=["s","o","^"]
labels=["必要性 N","逐项相乘 N × D","分开拼接 [N, D]"]
fig=plt.figure(figsize=(13.4,6.1),facecolor=paper)
def text(x,y,t,size=10,color=ink,b=False,**kw):
    fig.text(x,y,t,fontproperties=font(size,b),color=color,**kw)
text(.044,.894,"扩到 5,000 道训练题，难度分带来的额外收益仍不明确",19,ink,True)
text(.045,.833,"同一批 Arena 开发集投票   /   3,610 道首问，3,808 张票   /   Log-loss 越低越好",10.5,sub)
text(.045,.729,"直接用 AI 评分拟合偏好",13.5,ink,True)
text(.045,.675,"每个规模随机抽取 20 次训练子集，5,000 题使用全部评分",9.6,sub)
text(.548,.729,"将推算评分加入原模型",13.5,ink,True)
text(.548,.675,"用 5,000 题学习评分，在全部 31,456 张训练票上重新拟合",9.6,sub)
def axis(rect):
    ax=fig.add_axes(rect,facecolor=paper)
    ax.tick_params(length=0,pad=7,colors=sub,labelsize=9)
    for side in ax.spines.values():side.set_visible(False)
    ax.set_axisbelow(True)
    return ax
a=axis([.096,.232,.374,.366])
a.grid(axis="y",color="#d9e1e5",lw=.8)
a.set_xlim(0,5130)
a.set_ylim(.64180,.64518)
a.set_xticks([100,1000,2000,3000,4000,5000],["100","1,000","2,000","3,000","4,000","5,000"])
a.set_yticks([.642,.643,.644,.645])
a.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
a.set_xlabel("有直接评分的训练首问数",fontproperties=font(10),color=sub,labelpad=10)
for k,col,lab,mark,ls in zip(names,colors,labels,marks,["--","-","-."]):
    a.plot(sizes,[r[k+"_"+str(n)] for n in sizes],label=lab,color=col,marker=mark,lw=1.9,ms=5,ls=ls)
a.legend(prop=font(8.8),frameon=False,loc="upper right",bbox_to_anchor=(1.04,1.13),ncol=3,
         columnspacing=1.1,handletextpad=.45,handlelength=2)
b=axis([.652,.232,.241,.366])
b.grid(axis="x",color="#d9e1e5",lw=.8)
b.set_xlim(-.00277,.00044)
b.set_ylim(-.45,2.45)
b.axvline(0,color="#6b7982",lw=1.25,ls=(0,(3,3)))
b.set_xticks([-.0025,-.002,-.0015,-.001,-.0005,0],["−.0025","−.0020","−.0015","−.0010","−.0005","0"])
b.set_xlabel("相对原模型的 Log-loss 变化",fontproperties=font(10),color=sub,labelpad=10)
b.set_yticks([2,1,0],labels,fontproperties=font(9.6),color=ink)
for i,(k,col,mark) in enumerate(zip(names,colors,marks)):
    key="shared_"+k+"_5000"
    v=p["deltas"][key+" minus shared"]
    lo,hi=v["ci"]
    m=v["delta"]
    b.errorbar(m,2-i,xerr=[[m-lo],[hi-m]],fmt=mark,color=col,ms=7,lw=2,capsize=4,capthick=1.5)
    b.text(m,2-i+.18,("−" if m<0 else "+")+f"{abs(m):.6f}",ha="center",color=col,fontsize=9.3,weight="bold")
    b.text(1.05,2-i,f'{p["loss"][key]:.6f}',transform=b.get_yaxis_transform(),ha="left",va="center",color=ink,fontsize=9.6)
text(.905,.618,"Log-loss",9.5,sub,True)
text(.045,.052,"左图固定模型总体实力。右图以原模型 0.636174 为参照，横线为按首问配对抽样的 95% 区间，未校正多重比较。两图使用不同的训练方式。",9.5,sub)
fig.savefig(OUT/"learning_curve.png",dpi=150)
