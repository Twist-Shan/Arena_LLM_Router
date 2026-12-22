"""Single extension of nonlinear.py: add linear MiniLM to the shared function.
Select ridge strength against frozen smooth by five-fold training OOF only."""
import json,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import fit
from nonlinear import load,gate_features,OUT

GRID={"strong":3000.,"medium":300.,"weak":30.}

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
    start=np.r_[w.ravel(),np.zeros(linear.shape[1]+poly.shape[1]+x.shape[1])]
    for label,penalty in grid.items():
        J=np.column_stack([linear,poly,blocks["text"]*gap[:,None]])
        R=np.r_[reg,np.full(linear.shape[1],250.),np.full(poly.shape[1],1500.),np.full(x.shape[1],penalty)]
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
        res=minimize(fg,start/scale,jac=True,method="L-BFGS-B",
                     options=dict(maxiter=250,ftol=1e-10,gtol=1e-6))
        if not res.success:raise RuntimeError(res.message)
        w=res.x*scale
        output[label]=V@w[:p]+J[val]@w[p:]
        params[label+"_main"]=w[:p].reshape(len(s),d)
        params[label+"_shared"]=w[p:]
        start=w
    return output,params



def main():
    t=time.perf_counter()
    data=load()
    ids,a,b,y,_,_,_,fold,base_logits=data
    train=fold>=0
    with np.load(OUT/"nonlinear_weights.npz") as f:
        assert str(f["selected"])=="smooth"
        old=f["oof_logits"]
    ref=json.loads((OUT/"nonlinear.json").read_text())
    full={label:np.full(len(y),np.nan) for label in GRID}
    for k in range(5):
        pred,_=run_fold(data,k,GRID)
        for name,p in pred.items():full[name][fold==k]=p
        print(k,round(time.perf_counter()-t,1),flush=True)
    base=fit.nll(y[train],old)
    risks={"smooth":float(base.mean())}
    np.testing.assert_allclose(risks["smooth"],ref["train_oof_risks"]["smooth"],rtol=0,atol=1e-12)
    risks.update({label:float(fit.nll(y[train],vec[train]).mean()) for label,vec in full.items()})
    assert np.isfinite(list(risks.values())).all()
    best=min(risks,key=risks.get)
    result=dict(semantic_penalties=GRID,train_oof_risks=risks,selected_candidate=best,
                folds=5,n_train=int(train.sum()))
    fit.dump_json(OUT/"semantic_gap_choice.json",result)
    print(result,flush=True)
    np.savez(OUT/"semantic_gap_oof.npz",**{k:v[train] for k,v in full.items()},folds=fold[train])
    if best=="smooth":
        result["dev_evaluated"]=False
        fit.dump_json(OUT/"semantic_gap.json",result)
        return
    dev=~train
    final,params=run_fold(data,-1,{best:GRID[best]})
    with np.load(OUT/"nonlinear_weights.npz") as f:
        np.testing.assert_array_equal(f["dev_id"],ids[dev].astype("S64"))
        before=f["logits"]
    ref_loss=float(fit.nll(y[dev],before).mean())
    np.testing.assert_allclose(ref_loss,ref["dev_candidate"],rtol=0,atol=1e-12)
    q=final[best]
    np.savez(OUT/"semantic_gap_weights.npz",**params,selected=best,logits=q,
             dev_id=ids[dev].astype("S64"),oof_logits=full[best][train])
    diff=fit.nll(y[train],full[best][train])-base
    result.update(dev_evaluated=True,n_dev=int(dev.sum()),prompts_dev=len(set(ids[dev])),
                dev_smooth=ref_loss,dev_candidate=float(fit.nll(y[dev],q).mean()),
                dev_candidate_minus_smooth=fit.compare_two(ids[dev],y[dev],before,q),
                dev_candidate_minus_plus_structure=fit.compare_two(ids[dev],y[dev],base_logits[dev],q),
                oof_deltas=[float(diff[fold[train]==j].mean()) for j in range(5)])
    verify(data,result)
    fit.dump_json(OUT/"semantic_gap.json",result)
    print(result,round(time.perf_counter()-t,1),flush=True)


def verify(data,result):
    ids,a,b,y,tags,x,shape,folds,base=data
    dev=folds<0
    with np.load(OUT/"semantic_gap_weights.npz") as f:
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
        i,j=np.triu_indices(z.shape[1])
        phi=np.column_stack([phi,(z[:,i]*z[:,j]-f["poly_mean"])/f["poly_scale"],std[1]])
        scores=Z@W.T+np.outer(phi@U,f["strength"])
        logits=scores[np.arange(dev.sum()),a[dev]]-scores[np.arange(dev.sum()),b[dev]]
        np.testing.assert_allclose(logits,f["logits"],rtol=0,atol=1e-10)
        loss=-np.log(expit((2*y[dev]-1)*logits)).mean()
        np.testing.assert_allclose(loss,result["dev_candidate"],rtol=0,atol=1e-12)
        losses=fit.nll(y[~dev],f["oof_logits"])
        np.testing.assert_allclose(losses.mean(),result["train_oof_risks"][key],rtol=0,atol=1e-12)


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
