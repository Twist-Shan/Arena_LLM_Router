"""Frozen encoder versus existing Arena tags, never the test outcomes or custom labels."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from prepare import digest, split, dump_json
from arena_tags import SEVEN,EXTRA

LOCAL=BASE/"local"
OUT=LOCAL/"embedding_pilot"
GRID=[10000,3000,1000,300,100,30,10]


def inputs():
    with (LOCAL/"private/votes.jsonl").open(encoding="utf8") as fh:
        votes={v["battle"]:v for v in map(json.loads,fh) if v["split"] in {"train","dev"}}
    rows=[]
    with (LOCAL/"private/arena_features.jsonl").open(encoding="utf8") as fh:
        for t in map(json.loads,fh):
            v=votes.pop(t["battle"],None)
            if v is None:continue
            assert t["id"]==v["id"] and split(t["id"])==v["split"]
            rows.append((v,t["features"]))
    assert not votes
    ids=np.array([v["id"] for v,t in rows])
    train=np.array([v["split"]=="train" for v,t in rows])
    fit=train & np.array([int(digest("inner-8191-"+s)[:10],16)%5!=0 for s in ids])
    assert len(ids)==35264 and train.sum()==31456 and fit.sum()==25088
    assert not set(ids[fit])&set(ids[~fit]) and not set(ids[train])&set(ids[~train])
    names=sorted({v[k] for v,t in rows for k in "ab"})
    ix={v:i for i,v in enumerate(names)}
    a,b=(np.array([ix[v[k]] for v,t in rows],dtype=np.int32) for k in "ab")
    assert set(np.r_[a[fit],b[fit]])==set(range(len(ix)))
    tag=np.asarray([[t[k] for k in SEVEN+EXTRA] for v,t in rows],dtype=float)
    y=np.asarray([v["y"] for v,_ in rows],dtype=float)
    with np.load(OUT/"first_prompt.npz",allow_pickle=False) as file:
        byid={pid.decode():j for j,pid in enumerate(file["keys"])}
        assert set(byid)==set(ids)
        pos=np.array([byid[pid] for pid in ids])
        x=file["vectors"][pos].astype(float)
        truncated=file["tokens"][pos]>128
    return ids,a,b,y,tag,x,truncated,train,fit


def normalized(tag,x,mask):
    # Both input blocks have training total variance 10. No data-dependent PCA.
    z=(tag-tag[mask].mean(0))/tag[mask].std(0)
    h=x-x[mask].mean(0)
    h*=np.sqrt(10/np.square(h[mask]).sum(axis=1).mean())
    return dict(tags=z,semantic=h)


def design(mode,blocks,a,b,mask):
    z=np.column_stack([np.ones(mask.sum())]+[blocks[s][mask] for s in mode])
    d=z.shape[1]
    n=len(z)
    col=np.empty((n,2*d),dtype=np.int32)
    col[:,:d]=a[mask,None]*d+np.arange(d,dtype=np.int32)
    col[:,d:]=b[mask,None]*d+np.arange(d,dtype=np.int32)
    T=csr_matrix((np.c_[z,-z].ravel(),col.ravel(),np.arange(n+1,dtype=np.int32)*2*d),
                 shape=(n,d*(max(a.max(),b.max())+1)))
    freq=np.bincount(np.r_[a[mask],b[mask]],minlength=T.shape[1]//d)
    scale=np.outer(freq,.25*(z*z).mean(0)).ravel()
    return T,scale,d


def solve(T,diag,d,y,lam,w=None):
    reg=np.full(T.shape[1],lam,dtype=float)
    reg[::d]=1
    rescale=1/np.sqrt(reg+diag)
    def loss(c):
        w=c*rescale
        u=T@w
        return (np.logaddexp(0,u).sum()-y@u+.5*w@(reg*w),
                (T.T@(expit(u)-y)+reg*w)*rescale)
    start=np.zeros(T.shape[1]) if w is None else w/rescale
    sol=minimize(loss,start,method="L-BFGS-B",jac=True,
                 options={"ftol":1e-11,"maxiter":500,"gtol":1e-6})
    if not sol.success:raise ValueError(sol.message)
    return sol.x*rescale


def evaluate(mode,tag,x,a,b,y,mask,target,grid):
    blocks=normalized(tag,x,mask)
    T,diag,d=design(mode,blocks,a,b,mask)
    V,_,_=design(mode,blocks,a,b,target)
    w=None
    for lam in grid:
        w=solve(T,diag,d,y[mask],lam,w)
        u=V@w
        yield lam,np.column_stack((np.logaddexp(0,u)-y[target]*u,(u>0)==y[target]))


def probe():
    ids,a,b,y,tag,x,trunc,tr,fit=inputs()
    dev=~tr
    modes={"global":(),"tags":("tags",),"semantic":("semantic",),"both":("tags","semantic")}
    stats,scores={},{}
    for label,mode in modes.items():
        inner={lam:float(p[:,0].mean()) for lam,p in evaluate(mode,tag,x,a,b,y,fit,tr&~fit,GRID if mode else [1])}
        best=min(inner,key=inner.get)
        scores[label]=next(evaluate(mode,tag,x,a,b,y,tr,dev,[best]))[1]
        s=scores[label].mean(axis=0)
        stats[label]=dict(nll=float(s[0]),accuracy=float(s[1]),penalty=best,inner=inner)
        print(label,stats[label],flush=True)
    refpath=LOCAL/"tag_dev.json"
    if refpath.exists():
        ref=json.loads(refpath.read_text(encoding="utf8"))
        for name,alt in (("global","global"),("tags","seven_plus_extra")):
            assert abs(stats[name]["nll"]-ref["metrics"][alt]["loss"])<1e-5
    pairs=[("semantic","global"),("tags","global"),("semantic","tags"),
           ("both","global"),("both","tags"),("both","semantic")]
    _,g=np.unique(ids[dev],return_inverse=True)
    sizes=np.bincount(g)
    assert len(sizes)==3610
    D=np.column_stack([scores[u]-scores[v] for u,v in pairs])
    total=np.column_stack([np.bincount(g,weights=v) for v in D.T])
    gen=np.random.default_rng(5741)
    draws=[]
    for _ in range(3000):
        s=gen.integers(len(sizes),size=len(sizes))
        draws.append(total[s].sum(0)/sizes[s].sum())
    interval=np.quantile(draws,[.025,.975],axis=0)
    contrasts={}
    for pos,(u,v) in enumerate(pairs):
        i=2*pos
        contrasts[u+" minus "+v]=dict(nll=float(D[:,i].mean()),nll_ci=interval[:,i].tolist(),
           accuracy_pp=float(D[:,i+1].mean()*100),pp_ci=(100*interval[:,i+1]).tolist())
    result=dict(train_votes=int(tr.sum()),dev_votes=int(dev.sum()),train_items=len(set(ids[tr])),
               dev_items=len(sizes),dev_truncated_votes=int(trunc[dev].sum()),models=int(max(a.max(),b.max())+1),
               metrics=stats,contrasts=contrasts)
    dump_json(OUT/"dev.json",result)
    print(contrasts,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1): probe()
