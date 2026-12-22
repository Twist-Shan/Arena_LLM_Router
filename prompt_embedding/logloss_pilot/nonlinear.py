"""Can one shared difficulty function modulate differences in global model strength?

The shared term is (global_BT_A - global_BT_B) * f(tags,shape).
All base slopes stay model-specific.  The global direction, preprocessing and joint
ridge fit are learned inside each training fold. Full OOF scoring precedes dev.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import fit

OUT = fit.OUT
# Two independent block penalties, both applied to a total variance of 10.
GRID = {"linear":(250.,None), "smooth":(250.,1500.), "flex":(100.,300.)}
BASE = "plus_structure"

def load():
    ids,a,b,y,tags,x,_,train,_ = fit.inputs()
    folds=np.where(train,[int(fit.digest("inner-8191-"+s)[:10],16)%5 for s in ids],-1)
    with np.load(OUT/"structure.npz") as f:
        lookup={v.decode():i for i,v in enumerate(f["keys"])}
        shape=f["features"][[lookup[k] for k in ids]].astype(float)
    with np.load(OUT/"predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids.astype("S64"))
        np.testing.assert_array_equal(f["folds"],folds)
        baseline=np.empty(len(y))
        j=list(fit.SETTINGS).index(BASE)
        baseline[train]=f["train_logits"][:,j]
        baseline[~train]=f["dev_logits"][:,j]
    return ids,a,b,y,tags,x,shape,folds,baseline


def gate_features(blocks, tr, gap):
    z=np.clip(np.column_stack([blocks["tags"],blocks["shape"]]),-3,3)
    u,v=np.triu_indices(z.shape[1])
    poly=z[:,u]*z[:,v]
    params={}
    def norm(x,label):
        mean=x[tr].mean(0)
        scale=np.sqrt(x[tr].var(0).sum()/10)
        params[label+"_mean"]=mean
        params[label+"_scale"]=scale
        return np.ascontiguousarray((x-mean)*gap[:,None]/scale)
    return norm(z,"linear"),norm(poly,"poly"),params


def run_fold(data,k,grid):
    ids,a,b,y,tags,x,shape,folds,_=data
    tr=(folds>=0)&(folds!=k)
    val=folds==k
    assert not set(ids[tr])&set(ids[val])
    assert set(np.r_[a[tr],b[tr]])==set(range(max(a.max(),b.max())+1))
    # Initial strengths from a model-only Bradley-Terry fit on the training portion.
    H,h,_=fit.design((),{},a,b,tr)
    s=fit.ridge(H,h,np.ones(len(h)),y[tr],np.zeros(len(h)))
    gap=s[a]-s[b]
    params=dict(strength=s)
    blocks={}
    for name,src in zip(("tags","text","shape"),(tags,x,shape)):
        mean=src[tr].mean(0)
        sd=np.maximum(src[tr].std(0),1e-6)*np.sqrt(src.shape[1]/10)
        if name=="text":sd=np.sqrt(src[tr].var(0).sum()/10)
        blocks[name]=(src-mean)/sd
        params[name+"_mean"]=mean
        params[name+"_scale"]=sd
    linear,poly,extra=gate_features(blocks,tr,gap)
    params.update(extra)
    # Jointly regularize model-specific and shared coefficients.
    T,diag,d=fit.design(tuple(blocks),blocks,a,b,tr)
    V,_,_=fit.design(tuple(blocks),blocks,a,b,val)
    reg=np.tile(np.r_[1.,np.full(tags.shape[1]+x.shape[1],300.),np.full(shape.shape[1],500.)],len(s))
    output={}
    yt=y[tr]
    w=np.zeros((len(s),d))
    w[:,0]=s
    start=w.ravel()
    for label,(lamb,quad) in grid.items():
        J=linear if quad is None else np.column_stack([linear,poly])
        R=np.r_[reg,np.full(linear.shape[1],lamb),np.full(J.shape[1]-linear.shape[1],0. if quad is None else quad)]
        Jt=J[tr]
        D=np.r_[diag,.25*(Jt*Jt).sum(0)]
        scale=(D+R)**(-.5)
        p=len(reg)
        def fg(c):
            w=c*scale
            u=T@w[:p]+Jt@w[p:]
            e=expit(u)-yt
            loss=fit.nll(yt,u).sum()+.5*w@(R*w)
            grad=np.r_[T.T@e,Jt.T@e]+R*w
            return loss,grad*scale
        res=minimize(fg,np.r_[start,np.zeros(J.shape[1])]/scale,jac=True,method="L-BFGS-B",
                     options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
        if not res.success:raise RuntimeError(res.message)
        w=res.x*scale
        output[label]=V@w[:p]+J[val]@w[p:]
        params[label+"_main"]=w[:p].reshape(len(s),d)
        params[label+"_shared"]=w[p:]
        start=w[:p]
    return output,params


def verify(data,result):
    """Reconstruct full model utilities, then difference the two selected columns."""
    ids,a,b,y,tags,x,shape,folds,base=data
    dev=folds<0
    with np.load(OUT/"nonlinear_weights.npz",allow_pickle=False) as f:
        key=str(f["selected"])
        assert key==result["selected_candidate"]
        assert key==min(result["train_oof_risks"],key=result["train_oof_risks"].get)
        np.testing.assert_array_equal(f["dev_id"],ids[dev].astype("S64"))
        std=[(z[dev]-f[k+"_mean"])/f[k+"_scale"]
             for k,z in zip(["tags","text","shape"],[tags,x,shape])]
        W=f[key+"_main"]
        U=f[key+"_shared"]
        Z=np.column_stack([np.ones(dev.sum()),*std])
        z=np.clip(np.column_stack([std[0],std[2]]),-3,3)
        phi=(z-f["linear_mean"])/f["linear_scale"]
        if len(U)>z.shape[1]:
            i,j=np.triu_indices(z.shape[1])
            phi=np.column_stack([phi,(z[:,i]*z[:,j]-f["poly_mean"])/f["poly_scale"]])
        scores=Z@W.T+np.outer(phi@U,f["strength"])
        logits=scores[np.arange(dev.sum()),a[dev]]-scores[np.arange(dev.sum()),b[dev]]
        np.testing.assert_allclose(logits,f["logits"],rtol=0,atol=1e-10)
        loss=-np.log(expit((2*y[dev]-1)*logits)).mean()
        np.testing.assert_allclose(loss,result["dev_candidate"],rtol=0,atol=1e-12)
        losses=fit.nll(y[~dev],f["oof_logits"])
        np.testing.assert_allclose(losses.mean(),result["train_oof_risks"][key],rtol=0,atol=1e-12)
        diff=losses-fit.nll(y[~dev],base[~dev])
        return [float(diff[folds[~dev]==k].mean()) for k in range(5)]


def main():
    t=time.perf_counter()
    data=load()
    ids,a,b,y,_,_,_,fold,base=data
    train=fold>=0
    full={label:np.full(len(y),np.nan) for label in GRID}
    for k in range(5):
        pred,_=run_fold(data,k,GRID)
        for name,p in pred.items():full[name][fold==k]=p
        print(k,round(time.perf_counter()-t,1),flush=True)
    risks={label:float(fit.nll(y[train],vec[train]).mean()) for label,vec in full.items()}
    assert np.isfinite(list(risks.values())).all()
    best=min(risks,key=risks.get)
    old=float(fit.nll(y[train],base[train]).mean())
    freeze=dict(candidates=GRID,train_oof_risks=risks,plus_structure_oof=old,selected_candidate=best,
                promote_on_oof=risks[best]<old,folds=5,n_train=int(train.sum()))
    fit.dump_json(OUT/"nonlinear_choice.json",freeze)
    print(freeze,flush=True)
    dev=~train
    final,params=run_fold(data,-1,{best:GRID[best]})
    ref=float(fit.nll(y[dev],base[dev]).mean())
    assert np.isclose(ref,.63736992205,rtol=0,atol=1e-9)
    q=final[best]
    np.testing.assert_allclose(expit(q)+expit(-q),1,rtol=0,atol=1e-14)
    result=dict(**freeze,n_dev=int(dev.sum()),prompts_dev=len(set(ids[dev])),
                dev_plus_structure=ref,dev_candidate=float(fit.nll(y[dev],q).mean()),
                dev_candidate_minus_plus_structure=fit.compare_two(ids[dev],y[dev],base[dev],q))
    np.savez(OUT/"nonlinear_weights.npz",**params,selected=best,logits=q,
             dev_id=ids[dev].astype("S64"),oof_logits=full[best][train])
    result["oof_delta_per_fold"]=verify(data,result)
    fit.dump_json(OUT/"nonlinear.json",result)
    print(result,round(time.perf_counter()-t,1),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1): main()
