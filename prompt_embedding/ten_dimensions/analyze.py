"""Summarize the prompt-only ten-axis pilot. No answer, preference, or existing tag enters scoring."""
from pathlib import Path
import hashlib
import json
import itertools
import csv
import re

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BATCH = HERE.parent / "local" / "open100"
OUT = BATCH.parent / "ten_dimensions"
AXES = "KRMIFEGCVQ"
N_BOOT = 3000
BOOT_SEED, CV_SEED = 5077, 3917
REPS, PENALTIES = 20, (10, 3, 30)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    with (HERE/"rubric.tsv").open(encoding="utf-8-sig") as f:
        rubric=list(csv.reader(f, delimiter="\t"))[1:]
    assert "".join(r[0] for r in rubric)==AXES and all(len(r)==9 for r in rubric)
    freeze=json.loads((BATCH/"open_lock.json").read_text(encoding="utf8"))
    assert freeze["files"]["questions.jsonl"]==sha(BATCH/"questions.jsonl")
    ids=[f"P{i:03}" for i in range(1,101)]
    with (BATCH/"questions.jsonl").open(encoding="utf8") as f:
        questions={q["id"]:q["prompt"] for q in map(json.loads,f)}
    assert list(questions)==ids
    runs=[]
    files=[HERE/"rubric.tsv",HERE/"protocol.txt"]
    for c in "abc":
        fp=BATCH/f"ten_{c}.tsv"
        view=BATCH/f"blind_{c.upper()}.jsonl"
        with view.open(encoding="utf8") as f:
            shown=list(map(json.loads,f))
        assert len(shown)==100 and all(set(v)=={"id","prompt"} for v in shown)
        assert {v["id"]:v["prompt"] for v in shown}==questions
        files.extend([fp,view])
        r={}
        for line in fp.read_text(encoding="utf-8-sig").splitlines():
            pid,s=line.strip().split("\t")
            assert pid not in r and re.fullmatch(r"[0-4?]{10}",s),(pid,s)
            r[pid]=s
        assert sorted(r)==ids
        runs.append([r[k] for k in ids])
    mat=np.array([[[float(y) if y!="?" else np.nan for y in x] for x in run] for run in runs])
    assert mat.shape==(3,100,10)
    return rubric,questions,runs,mat,{p.name:sha(p) for p in files}


def ranks(x):
    r=rankdata(x, axis=-1,method="average")
    return r-r.mean(axis=-1,keepdims=True)


def rho(x,y):
    a,b=ranks(x),ranks(y)
    den=np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
    with np.errstate(invalid="ignore",divide="ignore"):
        return (a*b).sum(axis=-1)/den


def corr(x,y):
    keep=np.isfinite(x)&np.isfinite(y)
    if keep.sum()<3:
        return None
    r=rho(x[keep],y[keep])
    return float(r) if np.isfinite(r) else None


def pair(mat,med,i,j,rng):
    ok=np.isfinite(med[:,i])&np.isfinite(med[:,j])
    x,y=med[ok,i],med[ok,j]
    n=len(x)
    ii=rng.integers(n,size=(N_BOOT,n))
    draws=rho(x[ii],y[ii])
    draws=draws[np.isfinite(draws)]
    interval=np.quantile(draws,[0.025,0.975]).tolist() if len(draws)>N_BOOT*.9 else None
    xh,yh=x>=3,y>=3
    a,b,c=[int(u.sum()) for u in (xh&yh,xh&~yh,~xh&yh)]
    union=a+b+c
    return dict(first=AXES[i],second=AXES[j],n=n,rho=corr(x,y),interval=interval,
                resamples_valid=len(draws),by_run=[corr(r[:,i],r[:,j]) for r in mat],
                both=a,only_first=b,only_second=c,neither=n-union,
                jaccard=a/union if union else None,
                first_given_second=a/(a+c) if a+c else None,
                second_given_first=a/(a+b) if a+b else None)


def repeatability(mat,med,j):
    s=mat[:,:,j]
    available=np.isfinite(s)
    complete=available.all(axis=0)
    a=s[:,complete]
    d=med[complete,j]
    pos=(a>0).any(axis=0)
    agree=(np.ptp(a,axis=0)==0)
    gap=np.ptp(a,axis=0)
    return dict(n=len(d),unknown_ratings=int((~available).sum()),counts=np.bincount(d.astype(int),minlength=5).tolist(),
        core=int((d>=3).sum()),exact=int(agree.sum()),nonzero_n=int(pos.sum()),
        exact_nonzero=int((agree&pos).sum()),span2=int((gap>=2).sum()),
        split_core=int(np.logical_xor((a>=3).any(axis=0),(a>=3).all(axis=0)).sum()),
        pair_mae=float(np.mean([np.abs(a[k]-a[l]).mean() for k,l in itertools.combinations(range(3),2)])))


def predictability(med):
    # Fit separate cumulative probability forecasts for each dimension. Keep all four target
    # columns out of the input. Intercepts use only training data and are not penalized.
    x=med[np.isfinite(med).all(axis=1)]
    bits=(x[:,:,None]>=np.arange(1,5)).astype(float)
    n,d,t=bits.shape
    assert n>20
    rng=np.random.default_rng(CV_SEED)
    stats={lam:np.zeros((REPS,d)) for lam in PENALTIES}
    baseline=np.zeros((REPS,d))
    for rep in range(REPS):
        folds=np.array_split(rng.permutation(n),5)
        for hold in folds:
            tr=np.ones(n,dtype=bool)
            tr[hold]=False
            p=bits[tr].mean(0)
            diff=bits[hold]-p
            baseline[rep]+=(diff**2).sum(axis=(0,2))
            for j in range(d):
                X=bits[:,np.arange(d)!=j].reshape(n,(d-1)*t)
                X=X-X[tr].mean(axis=0)
                cov=X[tr].T@X[tr]
                y=bits[tr,j]-p[j]
                prod=X[tr].T@y
                for lam in PENALTIES:
                    coef=np.linalg.solve(cov+np.eye(len(cov))*lam,prod)
                    pred=np.clip(p[j]+X[hold]@coef,0.,1.)
                    pred=np.sort(pred,axis=1)[:,::-1]
                    stats[lam][rep,j]+=((bits[hold,j]-pred)**2).sum()
    out={}
    for j,dim in enumerate(AXES):
        denom=baseline[:,j].sum()
        scores={str(lam):(float(1-err[:,j].sum()/denom) if denom>0 else None) for lam,err in stats.items()}
        out[dim]=dict(n=n,skill=scores,base_loss=float(denom/(REPS*n*4)),
                      model_loss=float(stats[10][:,j].sum()/(REPS*n*4)))
    return out


def csvdump(name,data):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows(data)


def run():
    rubric,questions,raw,mat,hashes=load()
    OUT.mkdir(exist_ok=True)
    med=np.median(mat,axis=0) # any unknown -> missing in main analysis
    rng=np.random.default_rng(BOOT_SEED)
    pairs=[pair(mat,med,i,j,rng) for i,j in itertools.combinations(range(10),2)]
    with threadpool_limits(limits=1):
        cv=predictability(med)
    summary={k:repeatability(mat,med,j) for j,k in enumerate(AXES)}
    cases=[]
    table=[["ID",*AXES,"A","B","C","两分以上分歧","核心边界分歧"]]
    for i,key in enumerate(questions):
        codes=[v[i] for v in raw]
        score="".join("?" if np.isnan(x) else str(int(x)) for x in med[i])
        big="".join(k for j,k in enumerate(AXES) if np.ptp(mat[:,i,j])>=2)
        switch="".join(k for j,k in enumerate(AXES) if np.min(mat[:,i,j])<3<=np.max(mat[:,i,j]))
        cases.append(dict(id=key,codes=codes,score=score,big=big,switch=switch))
        table.append([key,*score,*(f"评分 {s}" for s in codes),big,switch])
    csvdump("ratings.csv",table)
    csvdump("pairs.csv",[["维度一","维度二","有效题数","Spearman","区间下界","区间上界","A","B","C",
         "共同核心","仅一核心","仅二核心","都非核心","Jaccard","一核心给定二核心","二核心给定一核心"]]+[
       [v["first"],v["second"],v["n"],v["rho"],*(v["interval"] or [None]*2),*v["by_run"],
        v["both"],v["only_first"],v["only_second"],v["neither"],v["jaccard"],
        v["first_given_second"],v["second_given_first"]] for v in pairs])
    csvdump("axes.csv",[["代号","维度","有效题数","0","1","2","3","4","核心","三次相同","至少一次非零","其中三次相同","相差至少两级","核心判断有分歧","折外预测改善","正则3","正则30"]]+[
         [k,rubric[j][1],r["n"],*r["counts"],r["core"],r["exact"],r["nonzero_n"],r["exact_nonzero"],
          r["span2"],r["split_core"],*(cv[k]["skill"][str(z)] for z in PENALTIES)]
         for j,(k,r) in enumerate(summary.items())])
    payload=dict(axes=AXES,hashes=hashes,settings=dict(bootstrap=N_BOOT,boot_seed=BOOT_SEED,fold_seed=CV_SEED,repeats=REPS,penalties=PENALTIES),
                 summary=summary,cv=cv,pairs=pairs,cases=cases)
    (OUT/"summary.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    for k,r in summary.items():
        print(k,r["n"],r["counts"],"core",r["core"],"exact",r["exact"],"active",r["exact_nonzero"],r["nonzero_n"],
              "gap",r["span2"],"cut",r["split_core"],"predict",cv[k]["n"],[round(s,3) if s is not None else None for s in cv[k]["skill"].values()])
    for v in sorted(pairs,key=lambda p: -abs(p["rho"] or 0))[:12]:
        print(v["first"]+v["second"],v["n"],round(v["rho"],3),np.round(v["interval"],3),np.round(v["by_run"],2),v["both"],v["only_first"],v["only_second"])
    return payload


if __name__=="__main__":
    run()
