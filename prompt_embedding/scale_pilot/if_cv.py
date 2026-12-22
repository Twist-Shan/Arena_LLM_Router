"""Five-fold training-only comparison of ways to encode Arena's IF score.
All methods use model-specific coefficients with the same fixed regularization.
No new votes, raw texts, or request annotations used here.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

LOCAL = Path(__file__).resolve().parents[1] / "local"
COMMON = ["specificity", "domain_knowledge", "complexity", "problem_solving",
          "creativity", "technical_accuracy", "real_world", "math", "creative_writing"]


def load_data():
    with (LOCAL/"private/votes.jsonl").open(encoding="utf8") as f:
        votes = {v["battle"]: v for v in map(json.loads, f) if v["split"]=="train"}
    data = []
    with (LOCAL/"private/arena_features.jsonl").open(encoding="utf8") as f:
        for feat in map(json.loads,f):
            vote = votes.pop(feat["battle"], None)
            if vote is None:
                continue
            assert vote["id"]==feat["id"]
            data.append((vote,feat["features"]))
    assert not votes and len(data)==31456
    ids=np.array([v["id"] for v,t in data])
    folds=np.array([int(hashlib.sha256(("3847:"+pid).encode()).hexdigest()[:12],16)%5 for pid in ids])
    models = sorted({v[m] for v,_ in data for m in ("a","b")})
    ix = {m:i for i,m in enumerate(models)}
    a,b = (np.array([ix[v[m]] for v,_ in data]) for m in ("a","b"))
    label=np.array([v["y"] for v,_ in data],dtype=float)
    base=np.array([[t[c] for c in COMMON] for v,t in data],float)
    score=np.array([t["if_score"] for v,t in data],float)
    assert set(score)==set(range(6)) and len(set(ids))==29951
    return ids,folds,a,b,label,base,score


def fit(x,a,b,y,train,width,penalty):
    z=(x-x[train].mean(0))/x[train].std(0)
    # Multiple IF columns share one unit of total variance, as for scalar inputs.
    if width>1:
        z[:,-width:] /= np.sqrt(width)
    z=np.column_stack((np.ones(len(x)),z))
    d=z.shape[1]
    cols=np.c_[a[:,None]*d+np.arange(d), b[:,None]*d+np.arange(d)]
    matrix=csr_matrix((np.c_[z,-z].ravel(),cols.ravel(),np.arange(len(x)+1)*2*d),
                      shape=(len(x),d*(1+max(max(a),max(b)))))
    T=matrix[train]
    labels=y[train]
    reg=np.full(T.shape[1],float(penalty))
    reg[::d]=1.
    def objective(w):
        u=T@w
        return np.logaddexp(0,u).sum()-labels@u+.5*w@(reg*w),T.T@(expit(u)-labels)+reg*w
    opt=minimize(objective,np.zeros(T.shape[1]),jac=True,method="L-BFGS-B",
                 options={"ftol":1e-12,"maxiter":450})
    if not opt.success:
        raise RuntimeError(opt.message)
    u=matrix[~train]@opt.x
    return np.column_stack((np.logaddexp(0,u)-y[~train]*u,(u>0)==y[~train]))


def study(penalty):
    ids,folds,a,b,y,base,score=load_data()
    variants={"none":np.empty((len(y),0)), "binary4":(score>=4)[:,None],
              "score":score[:,None], "thresholds":score[:,None]>=np.arange(1,6),
              "binary2":(score>=2)[:,None],"binary3":(score>=3)[:,None]}
    tables={}
    for name,features in variants.items():
        pred=np.full((len(y),2),np.nan)
        for i in range(5):
            seen=folds!=i
            assert not set(ids[seen]).intersection(ids[~seen])
            assert set(np.r_[a[seen],b[seen]]) == set(np.r_[a,b])
            pred[~seen]=fit(np.c_[base,features],a,b,y,seen,features.shape[1],penalty)
        assert np.isfinite(pred).all()
        tables[name]=pred
        print(penalty,name,pred.mean(0),flush=True)
    stats={m:dict(nll=p[:,0].mean(),accuracy=p[:,1].mean()) for m,p in tables.items()}
    pairs=[("score","binary4"),("score","none"),("thresholds","score"),
           ("binary4","none"),("score","binary2"),("score","binary3")]
    diffs=np.column_stack([tables[u]-tables[v] for u,v in pairs])
    _,gid=np.unique(ids,return_inverse=True)
    sizes=np.bincount(gid)
    totals=np.column_stack([np.bincount(gid,weights=col) for col in diffs.T])
    rng=np.random.default_rng(5741)
    boot=[]
    for _ in range(1200):
        ix=rng.integers(len(sizes),size=len(sizes))
        boot.append(totals[ix].sum(axis=0)/sizes[ix].sum())
    ci=np.quantile(boot,[.025,.975],axis=0)
    contrasts={}
    for i,(u,v) in enumerate(pairs):
        d=diffs[:,2*i:2*i+2]
        contrasts[u+" minus "+v]=dict(loss_change=d[:,0].mean(),loss_interval=ci[:,2*i].tolist(),
                pp=100*d[:,1].mean(),pp_interval=(100*ci[:,2*i+1]).tolist(),
                corrected=int((d[:,1]>0).sum()),new_errors=int((d[:,1]<0).sum()),
                per_fold=[d[folds==k].mean(0).tolist() for k in range(5)])
    return dict(n=len(y),groups=len(sizes),penalty=penalty,metrics=stats,contrasts=contrasts)


if __name__=="__main__":
    out=LOCAL/"scale_pilot"
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        for penalty in (300,100,1000):
            report=study(penalty)
            (out/f"train_cv_{penalty}.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
