"""Post hoc checks. Complete the old shared curves and shuffle the 10-D label vectors as units."""
import numpy as np
from threadpoolctl import threadpool_limits
from common import OUT, PRIOR, REPS, arguments, fit, normalized, grouped, dump
from infer import predict, tune
from nonlinear import gate_features

def run():
    data,idx,rows,reps=arguments()
    ids,a,b,y,tags,x,shape,folds,_,_=data
    dev=folds<0
    tr=~dev
    base,_=fit.blocks(data,tr)
    base.pop("ten")
    with np.load(OUT/"proxy_weights.npz") as f: s=f["strength"]
    with np.load(OUT/"proxy_predictions.npz") as f:
        pred={k:f[k] for k in f.files if k=="shared" or k.startswith("shared_")}
    with np.load(PRIOR/"proxy_predictions.npz") as f:
        np.testing.assert_array_equal(f["dev_id"],ids[dev].astype("S64"))
        pred["shared_N_D_500"]=f["shared_N_D_500"]
    gap=s[a]-s[b]
    linear,poly,_=gate_features(base,tr,gap)
    J=np.column_stack([linear[dev],poly[dev],base["text"][dev]*gap[dev,None]])
    weights={}
    def run_one(raw,label):
        z,mu,scale,keep=normalized(raw,tr)
        p,params=tune(y,a,b,tr,dev,base,z,"shared",s)
        model=np.column_stack([np.ones(dev.sum()),*[base[k][dev] for k in ("tags","text","shape")],z[dev]])@params["coef"].T
        j=np.arange(dev.sum())
        np.testing.assert_allclose(model[j,a[dev]]-model[j,b[dev]]+J@params["gate"],p,atol=1.e-9,rtol=0)
        pred[label]=p
        for k,v in dict(**params,mu=mu,scale=scale,keep=keep).items(): weights[label+"_"+k]=v
        print(label,fit.nll(y[dev],p).mean(),flush=True)
    ylab=np.column_stack(list(reps.values()))
    for size in [1000,500]:
        if size==1000:
            with np.load(OUT/"estimated_1000.npz") as f:z=f["features"]
        else:
            targets={r["key"]:ylab[j] for j,r in enumerate(rows[:size]) if np.isfinite(ylab[j]).all()}
            z,kern=predict(ids,x,tr,targets)
            with np.load(PRIOR/"proxy_500.npz") as f:
                np.testing.assert_array_equal(f["anchor_id"],kern["anchor_id"])
                np.testing.assert_allclose(kern["alpha"],f["alpha"],atol=1.e-9,rtol=0)
        for j,k in enumerate(REPS[:2]):
            run_one(z[:,j*10:j*10+10],f"shared_{k}_{size}")
    pairs=[(f"shared_{k}_5000",f"shared_{k}_{n}") for k in REPS for n in (500,1000)]
    early=grouped(ids[dev],y[dev],pred,pairs,idx[dev]>=5300)
    dump(OUT/"shared_curve.json",early)
    np.savez(OUT/"shared_curve_weights.npz",**weights)
    np.savez(OUT/"shared_curve_predictions.npz",**pred)
    rng=np.random.default_rng(6011)
    eligible=np.flatnonzero(np.isfinite(reps["N"][:5000]).all(1))
    assert len(eligible)==4979
    N=reps["N"][eligible]
    perms=np.stack([rng.permutation(len(N)) for _ in range(10)])
    merged=np.column_stack([N]+[N[i] for i in perms])
    targets={rows[j]["key"]:merged[i] for i,j in enumerate(eligible)}
    z,_=predict(ids,x,tr,targets)
    with np.load(OUT/"estimated_5000.npz") as f:
        np.testing.assert_allclose(z[:,:10],f["features"][:,:10],atol=1.e-9,rtol=0)
    for j,raw in enumerate(np.split(z[:,10:],10,axis=1)):
        run_one(raw,f"shuffle_{j+1:02}")
    stats={"seed":6011,"permutations":10}
    for key,mask in [("all",np.ones(dev.sum(),bool)),("new",idx[dev]>=5300),("previous",idx[dev]<5300)]:
        loss={k:float(fit.nll(y[dev][mask],p[mask]).mean()) for k,p in pred.items()}
        random=[v for k,v in loss.items() if k.startswith("shuffle_")]
        stats[key]=dict(loss=loss,shuffled_mean=float(np.mean(random)),lower_count=int(np.sum(np.array(random)<loss["shared_N_5000"])))
    np.savez(OUT/"control_weights.npz",**weights,perms=perms)
    np.savez(OUT/"control_predictions.npz",**pred)
    dump(OUT/"controls.json",stats)

if __name__=="__main__":
    with threadpool_limits(limits=1):run()
