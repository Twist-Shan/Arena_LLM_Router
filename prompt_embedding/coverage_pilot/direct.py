"""Training size comparison on one and the same newly annotated development subset."""
from labels import OUT,PLAN,REPS,SIZES,aligned,normalized,fit,dump,summarize
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

def solve(a,b,y,prior,tr,dev,raw,penalty):
    Z,mu,scale,keep=normalized(raw,tr)
    d=Z.shape[1]
    def objective(w):
        W=w.reshape(-1,d)
        u=offset+np.sum((W[i]-W[j])*X,axis=1)
        delta=expit(u)-Y
        g=np.empty_like(W)
        for k,col in enumerate(X.T):
            h=delta*col
            g[:,k]=np.bincount(i,weights=h,minlength=len(g))-np.bincount(j,weights=h,minlength=len(g))
        return fit.nll(Y,u).sum()+.5*penalty*(w@w),g.ravel()+penalty*w
    i,j,Y,offset,X=a[tr],b[tr],y[tr],prior[tr],Z[tr]
    result=minimize(objective,np.zeros(d*52),method="L-BFGS-B",jac=True,
                    options=dict(ftol=1e-12,gtol=1e-7,maxiter=350))
    if not result.success:raise RuntimeError(result.message)
    w=result.x.reshape(-1,d)
    u=prior[dev]+np.sum((w[a[dev]]-w[b[dev]])*Z[dev],axis=1)
    return u,(mu,scale,keep,w)

def main():
    data,idx,rows,reps=aligned()
    pid,a,b,y,_,_,_,fold,_,_=data
    other=(fold>=0)&(idx<0)
    assert not set(pid[other])&{v["key"] for v in rows}
    T,diag,_=fit.design((),{},a,b,other)
    s=fit.ridge(T,diag,np.ones(len(diag)),y[other],np.zeros(len(diag)))
    sub=idx>=0
    ids,a,b,y,idx=pid[sub],a[sub],b[sub],y[sub],idx[sub]
    dev=idx>=1000
    assert not set(ids[~dev])&set(ids[dev])
    offset=s[a]-s[b]
    params=dict(prior_strength=s,dev_id=ids[dev].astype("S64"))
    F={k:raw[idx] for k,raw in reps.items()}
    def run(ranks,lam,save=False):
        result={"global":offset[dev]}
        for size in SIZES:
            tr=np.isin(idx,ranks[:size])
            assert not (tr&dev).any() and len(set(ids[tr]))==size
            for k,raw in F.items():
                label=f"{k}_{size}"
                u,weight=solve(a,b,y,offset,tr,dev,raw,lam)
                result[label]=u
                if save:
                    for field,val in zip(("mu","scale","keep","weight"),weight):
                        params[label+"_"+field]=val
        return result
    lam=PLAN["direct_ridge"]
    pred=run(np.arange(1000),lam,True)
    np.savez(OUT/"direct_weights.npz",**params)
    np.savez(OUT/"direct_predictions.npz",**pred)
    pairs=[(f"{k}_1000",f"{k}_100") for k in REPS]
    pairs+=[(f"N_D_{z}",f"N_{z}") for z in SIZES]+[(f"N_D_{z}",f"NxD_{z}") for z in SIZES]
    pairs+=[(f"{k}_{z}","global") for z in SIZES for k in REPS]
    summary=summarize(ids[dev],y[dev],pred,pairs)
    summary.update(prior_train_votes=int(other.sum()),n_train_votes={str(z):int((idx<z).sum()) for z in SIZES},
                   penalty=lam)
    print("Direct",summary["loss"],summary["deltas"]["N_D_1000 minus N_D_100"],flush=True)
    def score(curve):
        return {k:float(fit.nll(y[dev],u).mean()) for k,u in curve.items()}
    summary["sensitivity"]={str(v):score(run(np.arange(1000),v)) for v in PLAN["secondary_ridge"]}
    rng=np.random.default_rng(PLAN["seed_subsets"])
    repeats=[score(run(rng.permutation(1000),lam)) for _ in range(PLAN["repeats"])]
    summary["resampled_training"]={k:dict(mean=float(np.mean([r[k] for r in repeats])),
        p10_p90=np.quantile([r[k] for r in repeats],[.10,.90]).tolist()) for k in pred}
    summary["resample_count"]=len(repeats)
    dump(OUT/"direct.json",summary)
    dump(OUT/"subsets.json",repeats)
    print("Sensitivity and resampled training complete.",flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
