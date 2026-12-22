"""Prompt-grouped out-of-fold optimization for Arena probability prediction."""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"embedding_pilot"))
from probe import inputs,design,digest,LOCAL
OUT=LOCAL/"logloss_pilot"
OUT.mkdir(parents=True,exist_ok=True)
# Per-block ridge precisions. Zero means no feature block.
SETTINGS={
    "baseline":(300,300,0,0),
    "more_text":(300,100,0,0),
    "less_text":(300,1000,0,0),
    "more_tags":(100,300,0,0),
    "less_tags":(1000,300,0,0),
    "plus_structure":(300,300,500,0),
    "plus_judge":(300,300,0,500),
    "plus_both":(300,300,500,500),
}
FEATURES=("tags","text","shape","ten")
BOOT=3000


def dump_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def load_data():
    ids,a,b,y,tags,x,_,train,_=inputs()
    folds=np.where(train,np.array([int(digest("inner-8191-"+k)[:10],16)%5 for k in ids]),-1)
    assert (folds==0).sum()==6368 and train.sum()==31456
    scores=json.loads((LOCAL/"ten_dimensions/summary.json").read_text(encoding="utf8"))
    with (LOCAL/"open100/sample_index.jsonl").open(encoding="utf8") as f:
        key={v["id"]:v["sha256"] for v in map(json.loads,f)}
    z={key[v["id"]]:np.array(list(v["score"]),float)/4 for v in scores["cases"] if "?" not in v["score"]}
    assert len(z)==99 and set(z)<=set(ids[train])
    with np.load(OUT/"structure.npz",allow_pickle=False) as f:
        byid={k.decode():i for i,k in enumerate(f["keys"])}
        assert set(byid)==set(ids)
        shape=f["features"][[byid[k] for k in ids]].astype(float)
        names=f["names"].tolist()
        assert np.isfinite(shape).all()
    return ids,a,b,y,tags,x,shape,folds,z,names


def student(ids,x,fit,teacher):
    # Each encoder sees only the training fold's complete anchor annotations.
    index={k:i for i,k in enumerate(ids) if fit[i] and k in teacher}
    rows=list(index.values())
    assert len(rows)>=50
    anchor=x[rows]
    y=np.stack([teacher[k] for k in index])
    # Nonlinear kernel (linear + degree two), with intercept. Unit norm input.
    def kernel(a):
        s=a@anchor.T
        return .5*(s+s*s)
    H=kernel(anchor)+np.eye(len(rows))
    A=np.linalg.inv(np.block([[H,np.ones((len(rows),1))],[np.ones((1,len(rows))),np.zeros((1,1))]]))
    coef=A[:,:-1]@y
    proxy=kernel(x)@coef[:-1]+coef[-1]
    # At anchors use leave-one-anchor-out predictions even on the training side.
    loo=y-coef[:-1]/np.diag(A)[:-1,None]
    if len(rows)>1:
        small=np.delete(np.delete(np.linalg.inv(A),0,0),0,1)
        testcoef=np.linalg.solve(small,np.vstack([y[1:],np.zeros((1,y.shape[1]))]))
        np.testing.assert_allclose(loo[0],(kernel(anchor[:1])[:,1:]@testcoef[:-1]+testcoef[-1:])[0],atol=1e-8)
    which={k:i for i,k in enumerate(index)}
    for j,k in enumerate(ids):
        if k in which:proxy[j]=loo[which[k]]
    return np.clip(proxy,0.,1.),dict(anchor=anchor,alpha=coef,anchor_id=np.array(list(index),dtype="S64"))


def blocks(data,fit):
    ids,a,b,y,tags,x,shape,folds,z,names=data
    proxy,params=student(ids,x,fit,z)
    params["shape_names"]=np.array(names)
    out={}
    for name,src in zip(FEATURES,(tags,x,shape,proxy)):
        loc=src[fit].mean(0)
        if name=="text":
            scale=np.sqrt(src[fit].var(0).sum()/10.)
        else:
            scale=np.maximum(src[fit].std(0),1e-6)*np.sqrt(src.shape[1]/10.)
        out[name]=(src-loc)/scale
        params[name+"_mean"]=loc
        params[name+"_scale"]=scale
    return out,params


def ridge(T,diag,reg,y,initial):
    # Reparameterization keeps a single feature fit identical to the earlier baseline.
    scale=(reg+diag)**(-.5)
    def fg(c):
        w=c*scale
        u=T@w
        return np.logaddexp(0,u).sum()-y@u+.5*w@(reg*w),(T.T@(expit(u)-y)+reg*w)*scale
    res=minimize(fg,initial/scale,method="L-BFGS-B",jac=True,
                 options={"ftol":1e-11,"maxiter":400,"gtol":1e-7})
    if not res.success:raise ValueError(res.message)
    return res.x*scale


def fold(data,k,controls=None):
    ids,a,b,y,tags,x,shape,folds,z,names=data
    fit=(folds>=0)&(folds!=k)
    val=folds==k
    assert not set(ids[fit])&set(ids[val])
    assert set(np.r_[a[fit],b[fit]])==set(range(max(a.max(),b.max())+1))
    blk,params=blocks(data,fit)
    T,diag,d=design(FEATURES,blk,a,b,fit)
    V,_,_=design(FEATURES,blk,a,b,val)
    M=T.shape[1]//d
    if controls is not None:
        if k<0:
            with np.load(controls/"predictions.npz") as cached:
                np.testing.assert_array_equal(cached["ids"],ids.astype("S64"))
                np.testing.assert_array_equal(cached["folds"],folds)
                immutable=cached["dev_logits"]
            with np.load(controls/"bt_weights.npz") as cached:
                for key,setting in SETTINGS.items():
                    if not setting[-1]:
                        params[key+"_weights"]=cached[key+"_weights"]
        else:
            with np.load(controls/f"train_fold{k}.npz") as cached:
                np.testing.assert_array_equal(cached["idx"],np.flatnonzero(val))
                immutable=cached["logits"]
    result=[]
    baseline=None
    for j,(label,settings) in enumerate(SETTINGS.items()):
        if controls is not None and not settings[-1]:
            result.append(immutable[:,j])
            continue
        reg0=np.concatenate([[1.],*[np.full(blk[s].shape[1],lam or 1.e12) for s,lam in zip(FEATURES,settings)]])
        reg=np.tile(reg0,M)
        # Simulate a zero prior variance for excluded blocks.
        w0=np.zeros(len(reg)) if baseline is None else baseline.copy()
        w=ridge(T,diag,reg,y[fit],w0)
        w[reg>1e10]=0
        if baseline is None:baseline=w.copy()
        result.append(V@w)
        if k<0:params[label+"_weights"]=w.reshape(M,d)
    if k<0:
        params["model_count"]=M
        np.savez(OUT/"bt_weights.npz",**params)
    return np.column_stack(result)


def nll(y,u):
    return np.logaddexp(0,u)-y*u


def stack(y,u,indices):
    X=u[:,indices]
    init=np.ones(len(indices))/len(indices)
    def obj(w):
        pred=X@w
        # Weak regularization for highly similar base predictors, no intercept.
        return nll(y,pred).sum()+.05*w@w,X.T@(expit(pred)-y)+.1*w
    sol=minimize(obj,init,method="L-BFGS-B",jac=True,bounds=[(0.,2.)]*len(indices),
                 options={"ftol":1.e-13,"maxiter":800})
    assert sol.success,sol.message
    w=np.zeros(u.shape[1])
    w[indices]=sol.x
    return w


def paired_intervals(ids,dif):
    _,g=np.unique(ids,return_inverse=True)
    count=np.bincount(g)
    total=np.column_stack([np.bincount(g,weights=v) for v in dif.T])
    rng=np.random.default_rng(5741)
    draws=[]
    for _ in range(BOOT):
        take=rng.integers(len(count),size=len(count))
        draws.append(total[take].sum(0)/count[take].sum())
    return np.quantile(draws,[.025,.975],axis=0)


def compare_two(ids,y,before,after):
    dif=nll(y,after)-nll(y,before)
    return dict(delta=float(dif.mean()),ci=paired_intervals(ids,dif[:,None])[:,0].tolist())


def compare(ids,y,dev_logits,reference):
    labels=list(dev_logits)
    losses=np.column_stack([nll(y,dev_logits[k]) for k in labels])
    assert np.isfinite(losses).all()
    assert abs(losses[:,0].mean()-reference)<1.e-6
    pairs=[(k,"baseline") for k in labels[1:]]+[("plus_both","plus_structure"),("stack","no_judge_stack")]
    dif=np.column_stack([losses[:,labels.index(k)]-losses[:,labels.index(j)] for k,j in pairs])
    ci=paired_intervals(ids,dif)
    return dict(loss=dict(zip(labels,losses.mean(0).tolist())),
                deltas={k+" minus "+j:dict(delta=float(dif[:,i].mean()),ci=ci[:,i].tolist()) for i,(k,j) in enumerate(pairs)})


def run(data=None,controls=None):
    if data is None:
        data=load_data()
    ids,a,b,y,tags,x,shape,folds,z,names=data
    start=time.perf_counter()
    train=folds>=0
    raw=np.full((len(y),len(SETTINGS)),np.nan)
    for k in range(5):
        raw[folds==k]=fold(data,k,controls)
        np.savez(OUT/f"train_fold{k}.npz",idx=np.flatnonzero(folds==k),logits=raw[folds==k])
        print("OOF",k,round(time.perf_counter()-start,1),np.round(nll(y[folds==k,None],raw[folds==k]).mean(0),6),flush=True)
    assert np.isfinite(raw[train]).all()
    labels=list(SETTINGS)
    yt=y[train]
    oof=raw[train]
    # Freeze all choices before computing any development predictions.
    splits=list(range(5))
    risk=nll(yt[:,None],oof).mean(0)
    split_pick=int(np.argmin(risk[splits]))
    coef={"temperature":stack(yt,oof,[0]),"block_tuned":stack(yt,oof,[split_pick]),
          "no_judge_stack":stack(yt,oof,list(range(6))),"stack":stack(yt,oof,list(range(8)))}
    chosen=dict(train_anchors=len(z),base_settings=SETTINGS,shape_features=names,
                oof_raw_nll=dict(zip(labels,risk.tolist())),best_block=labels[split_pick],
                calibration={key:dict(zip(labels,w.tolist())) for key,w in coef.items()})
    dump_json(OUT/"train_choice.json",chosen)
    print("Pre-development selection",chosen,flush=True)
    pred=fold(data,-1,controls)
    dev_logits={k:pred[:,i] for i,k in enumerate(labels)}
    for k,w in coef.items():dev_logits[k]=pred@w
    prev=json.loads((LOCAL/"embedding_pilot/dev.json").read_text(encoding="utf8"))
    result=compare(ids[~train],y[~train],dev_logits,prev["metrics"]["both"]["nll"])
    result.update(n_train=len(yt),n_dev=len(pred),dev_prompts=len(set(ids[~train])),primary="stack")
    dump_json(OUT/"dev.json",result)
    np.savez(OUT/"predictions.npz",ids=ids.astype("S64"),folds=folds,train_logits=oof,dev_logits=pred)
    print("Finished",round(time.perf_counter()-start,1),result["loss"],result["deltas"]["stack minus baseline"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):run()
