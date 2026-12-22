"""Secondary training-only check: change held-out questions and compare three direct scores."""
import numpy as np
from threadpoolctl import threadpool_limits
from labels import OUT,REPS,PLAN,aligned,dump,summarize,fit
from direct import solve

def main():
    data,idx,rows,reps=aligned()
    ids,a,b,y,_,_,_,fold,_,_=data
    take=(idx>=0)&(idx<1000)
    with np.load(OUT/"direct_weights.npz") as w:s=w["prior_strength"]
    ids,a,b,y,idx=ids[take],a[take],b[take],y[take],idx[take]
    assert len(set(ids))==1000
    rng=np.random.default_rng(9439)
    groups=rng.permutation(1000).reshape(10,100)
    prior=s[a]-s[b]
    pred={"global":prior}
    sizes=(100,250,500,750,900)
    for k in REPS:
        for sz in sizes:
            pred[f"{k}_{sz}"]=np.full(len(y),np.nan)
    for test_ix in groups:
        remaining=rng.permutation(np.setdiff1d(np.arange(1000),test_ix))
        val=np.isin(idx,test_ix)
        for sz in sizes:
            tr=np.isin(idx,remaining[:sz])
            assert not set(ids[tr])&set(ids[val])
            for k,raw in reps.items():
                pred[f"{k}_{sz}"][val]=solve(a,b,y,prior,tr,val,raw[idx],PLAN["direct_ridge"])[0]
    contrasts=[(f"{k}_900",f"{k}_100") for k in REPS]
    contrasts+=[(f"{k}_900","global") for k in REPS]+[("NxD_900","N_900"),("N_D_900","N_900"),("NxD_900","N_D_900")]
    res=summarize(ids,y,pred,contrasts)
    res.update(seed=9439,heldout_folds=10)
    dump(OUT/"folds.json",res)
    np.savez(OUT/"folds_predictions.npz",test_groups=groups,**pred)
    print(res["loss"],res["deltas"])
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
