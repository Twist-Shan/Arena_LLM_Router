"""Retrain on all preference votes, changing only the number of labeled first prompts."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from labels import OUT,PLAN,REPS,aligned,normalized,fit,dump,summarize
from nonlinear import gate_features

def tune(y,a,b,tr,dev,base,z,mode,strength):
    inputs={**(base if mode!="solo" else {}),"extra":z}
    T,diag,d=fit.design(tuple(inputs),inputs,a,b,tr)
    V,_,_=fit.design(tuple(inputs),inputs,a,b,dev)
    rates=dict(tags=300.,text=300.,shape=500.,extra=PLAN["proxy_ridge"])
    penalty=np.r_[1.,np.concatenate([np.full(mat.shape[1],rates[k]) for k,mat in inputs.items()])]
    reg=np.tile(penalty,len(strength))
    w0=np.zeros((len(strength),d))
    w0[:,0]=strength
    state={}
    if mode=="shared":
        gap=strength[a]-strength[b]
        linear,poly,_=gate_features(base,tr,gap)
        J=np.column_stack([linear,poly,base["text"]*gap[:,None]])
        full_reg=np.r_[reg,np.full(linear.shape[1],250.),np.full(poly.shape[1],1500.),np.full(base["text"].shape[1],300.)]
        # Include the shared columns without materializing a second dense copy of the sparse pair design.
        Jt=J[tr]
        scale=(full_reg+np.r_[diag,.25*(Jt*Jt).sum(0)])**(-.5)
        start=np.r_[w0.ravel(),np.zeros(J.shape[1])]
        p=len(reg)
        def fn(c):
            w=c*scale
            u=T@w[:p]+Jt@w[p:]
            err=fit.expit(u)-y[tr]
            return fit.nll(y[tr],u).sum()+.5*w@(full_reg*w),(np.r_[T.T@err,Jt.T@err]+full_reg*w)*scale
        res=fit.minimize(fn,start/scale,jac=True,method="L-BFGS-B",options=dict(maxiter=350,ftol=1e-11,gtol=1e-7))
        if not res.success:raise RuntimeError(res.message)
        w=res.x*scale
        pred=V@w[:p]+J[dev]@w[p:]
        state["gate"]=w[p:]
        w=w[:p]
    else:
        w=fit.ridge(T,diag,reg,y[tr],w0.ravel())
        pred=V@w
    state["coef"]=w.reshape(len(strength),d)
    return pred,state

def main():
    start=time.perf_counter()
    data,idx,rows,reps=aligned()
    ids,a,b,y,tags,x,shape,folds,_,_=data
    tr=folds>=0
    dev=~tr
    base,prior=fit.blocks(data,tr)
    base.pop("ten")
    with np.load(fit.OUT/"semantic_gap_weights.npz") as z:
        np.testing.assert_array_equal(ids[dev].astype("S64"),z["dev_id"])
        assert str(z["selected"])=="medium"
        s=z["strength"]
        shared=z["logits"]
    with np.load(fit.OUT/"predictions.npz") as z:
        np.testing.assert_array_equal(ids.astype("S64"),z["ids"])
        structure=z["dev_logits"][:,list(fit.SETTINGS).index("plus_structure")]
    prediction=dict(global_bt=(s[a]-s[b])[dev],structure=structure,shared=shared)
    np.testing.assert_allclose([fit.nll(y[dev],v).mean() for v in prediction.values()],
                               [.645024582,.637369922,.636174454],atol=1e-8,rtol=0)
    joined=np.column_stack(list(reps.values()))
    valid=np.isfinite(joined).all(axis=1)
    evaluation=np.array([np.flatnonzero(idx==i)[0] for i in range(1000,1300)])
    assert dev[evaluation].all()
    statistics={}
    sizes=PLAN["proxy_sizes"]
    for size in sizes:
        labels={r["key"]:joined[k] for k,r in enumerate(rows[:size]) if valid[k]}
        assert not set(labels)&set(ids[dev])
        proxy,params=fit.student(ids,x,tr,labels)
        complete_eval=valid[1000:]
        error=proxy[evaluation][complete_eval]-joined[1000:][complete_eval]
        statistics[str(size)]=dict(complete_training_labels=len(labels),development_complete=int(complete_eval.sum()),
                      need_mae=float(4*np.abs(error[:,:10]).mean()),
                      difficulty_mae=float(4*np.abs(error[:,30:]).mean()))
        params.update({k:v for k,v in prior.items() if k.startswith(("shape_","tags_","text_"))})
        params["strength"]=s
        for key,raw in zip(REPS,np.split(proxy,[10,20],axis=1)):
            z,mu,scale,keep=normalized(raw,tr)
            for k,v in zip(("mu","scale","keep"),(mu,scale,keep)):params[key+"_"+k]=v
            for mode in (["solo","aug","shared"] if key=="N_D" else ["solo","aug"]):
                label=f"{mode}_{key}_{size}"
                u,state=tune(y,a,b,tr,dev,base,z,mode,s)
                prediction[label]=u
                for k,v in state.items():params[mode+"_"+key+"_"+k]=v
                print(label,round(time.perf_counter()-start,1),flush=True)
        np.savez(OUT/f"proxy_{size}.npz",**params)
    comparison=[]
    for mode,ref in (("solo","global_bt"),("aug","structure"),("shared","shared")):
        ks=REPS if mode!="shared" else ["N_D"]
        for key in ks:
            comparison+=[(f"{mode}_{key}_{sz}",ref) for sz in sizes]
            comparison.append((f"{mode}_{key}_1000",f"{mode}_{key}_100"))
        if mode!="shared":comparison+=[(f"{mode}_N_D_{sz}",f"{mode}_N_{sz}") for sz in sizes]
    result=summarize(ids[dev],y[dev],prediction,comparison)
    result.update(n_train=int(tr.sum()),diagnostic=statistics)
    dump(OUT/"proxy.json",result)
    np.savez(OUT/"proxy_predictions.npz",dev_id=ids[dev].astype("S64"),**prediction)
    print(result["loss"],statistics,flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
