"""Recompute cross-judge agreement and paired intervals, without prompts or network."""
import csv, hashlib, json, sys
from pathlib import Path
from itertools import combinations, product
import numpy as np
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, colors
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel200.agreement import mean, pair_scores
OUT=ROOT/"local"/"panel8"
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
plan=read(ROOT/"panel8"/"plan.json")
meta=read(OUT/"agreement.json")
models=[v["short"] for v in plan["models"]]
names=["DS","Qwen4","GLM","Hy4","Sonnet","Hydrogen","Kimi","Luna"]
def table():
    with np.load(OUT/"panel.npz",allow_pickle=False) as f:
        x=f["scores"]
        assert f["models"].tolist()==[m["id"] for m in plan["models"]]==meta["new"]["models"]
        assert "".join(f["axes"])==plan["axes"]
    assert hashlib.sha256((OUT/"panel.npz").read_bytes()).hexdigest()==meta["new"]["input_sha256"]
    assert x.shape==(8,5,200,10)
    with (OUT/"pairs.csv").open(encoding="utf-8-sig") as stream:
        lookup={(r["left"],r["right"],r["view"]):r for r in csv.DictReader(stream)
            if r["axis"]=="overall" and r["panel"]=="new" and r["view"].startswith("between")}
    cnt=np.vstack([np.ones(200),np.random.default_rng(meta["seed"]).multinomial(200,np.full(200,.005),size=meta["bootstrap_draws"])])
    def kappa(l,r,weights):
        return mean(pair_scores(l,r,weights)[0][:,:,4],axis=1)
    complete=np.isfinite(x).all((0,1))
    fixed=np.where(complete,x,np.nan)
    means=mean(x,1)
    rows=[]
    grids=np.full((2,8,8),np.nan)
    for i,j in combinations(range(8),2):
        def score(a,w):
            s=np.mean([kappa(a[i,q],a[j,r],w) for q,r in product(range(5),repeat=2)],axis=0)
            m=kappa(mean(a[i],0),mean(a[j],0),w)
            return s,m
        s,m=score(x,cnt)
        sm,mm=score(fixed,cnt[:1])
        v=[lookup[meta["new"]["models"][i],meta["new"]["models"][j],"between_"+suffix]
           for suffix in ["single","mean3","mean5"]]
        np.testing.assert_allclose([s[0],m[0]],[float(v[0]["qwk"]),float(v[2]["qwk"])],atol=1.e-12,rtol=0)
        row={"judge_A":models[i],"judge_B":models[j]}
        for key,values in [("single",s),("mean5",m),("mean5_minus_single",m-s)]:
            row[key]=values[0]
            row[key+"_lo95"],row[key+"_hi95"]=np.quantile(values[1:],[.025,.975])
        row.update(mean3=v[1]["qwk"],mae_single=v[0]["mae"],mae_mean5=v[2]["mae"],
            common_single=sm[0],common_mean5=mm[0])
        gap=means[i]-means[j]
        for k,ax in enumerate(plan["axes"]):
            row[ax+"_A_minus_B"]=np.nanmean(gap[:,k])
            row[ax+"_paired_prompts"]=int(np.isfinite(gap[:,k]).sum())
        row["avg_A_minus_B"]=np.nanmean(gap,0).mean()
        rows.append(row)
        grids[:,i,j]=grids[:,j,i]=[s[0],m[0]]
    rows.sort(key=lambda r:-r["mean5"])
    with (OUT/"cross_pairs.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for i,view in enumerate(["between_single","between_mean5"]):
        np.testing.assert_allclose(np.nanmean(grids[i]),meta["new"][view]["overall"]["qwk"],rtol=0,atol=1.e-12)
    print("all pairs",np.nanmean(grids,(1,2)),"common",complete.sum(),
          [np.mean([row[k] for row in rows]) for k in ("common_single","common_mean5")])
    print("Delta >0",sum(r["mean5_minus_single"]>0 for r in rows),
          "pointwise CI >0",sum(r["mean5_minus_single_lo95"]>0 for r in rows))
    return grids

def draw(grids):
    fonts=set(font_manager.get_font_names())
    family=next(f for f in ["Microsoft YaHei","Noto Sans CJK SC","PingFang SC","Source Han Sans SC"] if f in fonts)
    ink="#142e44"; muted="#496277"
    plt.rcParams.update({"font.family":family,"font.size":10})
    fig=plt.figure(figsize=(16,8.35),facecolor="white")
    def text(x,y,string,size=11,c=ink,weight="normal",align="left"):
        fig.text(x,y,string,fontsize=size,color=c,fontweight=weight,ha=align,va="center")
    text(.035,.932,"八个模型对同一批首问的打分有多接近？",21,weight="bold")
    text(.035,.874,"Arena   /   200 道训练首问   ·   10 项能力的必要性评分   ·   二次加权 κ 越接近 1，评分越一致",11.5,muted)
    cmap=colors.LinearSegmentedColormap.from_list("scale",["#f2f6f6","#cbe6e2","#80c5bf","#338c91","#11566b","#0d354c"])
    normal=colors.Normalize(.69,.90)
    cax=fig.add_axes([.747,.918,.222,.018])
    cb=fig.colorbar(matplotlib.cm.ScalarMappable(norm=normal,cmap=cmap),cax=cax,
               orientation="horizontal",ticks=[.70,.75,.80,.85,.90])
    cb.outline.set_visible(False)
    cax.tick_params(length=0,labelsize=9.5,colors=muted)
    for t,(x,title) in enumerate([(.035,"每个模型评一次"),(.525,"每个模型评五次后取均值")]):
        text(x,.792,title,15,weight="bold")
        text(x+.44,.791,f"平均 κ   {np.nanmean(grids[t]):.3f}",13,"#0d676b","bold","right")
        ax=fig.add_axes([x+.052,.238,.388,.47])
        ax.imshow(np.ma.masked_invalid(grids[t]),norm=normal,cmap=cmap,aspect="auto",interpolation="nearest")
        ax.set_xticks(range(8),names)
        ax.set_yticks(range(8),names)
        ax.xaxis.tick_top()
        ax.tick_params(axis="both",length=0,pad=6,colors=muted,labelsize=9.3)
        ax.spines[:].set_visible(False)
        for k in np.arange(.5,7.9,1):
            ax.axhline(k,color="white",lw=2)
            ax.axvline(k,color="white",lw=2)
        for i,j in product(range(8),repeat=2):
            v=grids[t,i,j]
            ax.text(j,i,"–" if i==j else f"{v:.3f}",color="#a2b3bd" if i==j else ("white" if v>=.815 else "#0d3040"),
                    fontsize=10.8,ha="center",va="center",fontweight="bold" if v==np.nanmax(grids[t]) else "normal")
        yy=.193
        text(x+.048,yy,"平均",10,muted,"bold","right")
        for k,v in enumerate(np.nanmean(grids[t],1)):
            text(x+.052+.388*(k+.5)/8,yy,f"{v:.3f}",10.6,ink,"bold","center")
    fig.add_artist(plt.Line2D([.035,.965],[.151,.151],lw=1,color="#d3dde3",transform=fig.transFigure))
    text(.035,.105,"左图对每对模型的 25 种单轮组合取平均。右图先按题、按维度取各模型的五轮均分，保留小数。两图均按十个维度等权汇总。",10.7,muted)
    text(.035,.059,"底行是每个模型与其他七个模型的平均 κ。缺分按维度跳过。两图使用同一色标，空白对角线表示不比较模型自身。",10.7,muted)
    fig.savefig(OUT/"cross_pairs.png",dpi=130)
    plt.close(fig)
if __name__=="__main__":
    with threadpool_limits(limits=1):
        draw(table())
