"""Fit direct scores with a common global prior. Additional residual fit uses existing cross-fitted logits."""
import numpy as np
from threadpoolctl import threadpool_limits
from common import *

def backbone(data):
    # Out-of-fold reference predictions for training, refit-training predictions for development.
    ids,a,b,y,tags,x,shape,folds,_,_=data
    dev=folds<0
    out=np.empty(len(ids))
    with np.load(fit.OUT/"semantic_gap_weights.npz") as f:
        out[~dev]=f["oof_logits"]
        out[dev]=reference(data,dev)
    np.testing.assert_allclose(fit.nll(y[~dev],out[~dev]).mean(),.6378474510769971,rtol=0,atol=1e-8)
    return out

def run():
    data,idx,rows,reps=arguments()
    s=external(data,idx)
    shared=backbone(data)
    ids,a,b,y=data[:4]
    sel=idx>=0
    ids,a,b,y,ix,shared=ids[sel],a[sel],b[sel],y[sel],idx[sel],shared[sel]
    dev=ix>=5000
    new=ix[dev]>=5300
    prior=s[a]-s[b]
    block={k:v[ix] for k,v in reps.items()}
    save={"global_strength":s,"dev_keys":ids[dev].astype("S64")}
    preds={"global":prior[dev],"shared":shared[dev]}
    subsets={}
    def run_one(k,sz,pen,order=None,refined=False,keep=False):
        tr=(ix<sz) if order is None else np.isin(ix,order[:sz])
        assert len(set(ids[tr]))==sz and not np.any(dev&tr)
        p,w=solve(a,b,y,shared if refined else prior,tr,dev,block[k],pen)
        label=("resid_" if refined else "")+k+"_"+str(sz)
        if keep:
            for f,v in zip(("mu","scale","keep","w"),w):save[label+"_"+f]=v
            preds[label]=p
        return float(fit.nll(y[dev],p).mean())
    for z in SIZES:
        for k in REPS:
            run_one(k,z,PLAN["ridge"],keep=True)
            if z in PLAN["proxy_sizes"]:run_one(k,z,PLAN["ridge"],refined=True,keep=True)
    pairs=[]
    for k in REPS:
        pairs.extend([(k+"_5000",k+"_1000"),(k+"_5000","global"),(k+"_5000","shared"),
                      ("resid_"+k+"_5000","shared"),("resid_"+k+"_5000","resid_"+k+"_1000")])
    for v in ("","resid_"):
        pairs.extend([(v+"N_D_5000",v+"N_5000"),(v+"NxD_5000",v+"N_5000"),(v+"N_D_5000",v+"NxD_5000")])
    report=grouped(ids[dev],y[dev],preds,pairs,new)
    report.update(ridge=PLAN["ridge"],prior_votes=int((idx<0).sum()),train_votes={str(n):int((ix<n).sum()) for n in SIZES})
    np.savez(OUT/"direct_weights.npz",**save)
    np.savez(OUT/"direct_predictions.npz",**preds)
    dump(OUT/"direct.json",report)
    print(report["all"]["loss"],flush=True)
    for pen in PLAN["sensitivity"]:
        subsets[str(pen)]={k+"_"+str(sz):run_one(k,sz,pen) for sz in (1000,5000) for k in REPS}
    rng=np.random.default_rng(PLAN["subset_seed"])
    draws=[]
    for _ in range(PLAN["subsets"]):
        order=rng.permutation(5000)
        draws.append({k+"_"+str(z):run_one(k,z,PLAN["ridge"],order) for z in [100,500,1000,2000,3000,4000] for k in REPS})
    means={k:float(np.mean([v[k] for v in draws])) for k in draws[0]}
    means.update({k+"_5000":report["all"]["loss"][k+"_5000"] for k in REPS})
    dump(OUT/"resample.json",dict(ridge=subsets,repeats=draws,mean=means))
    print(means,flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
