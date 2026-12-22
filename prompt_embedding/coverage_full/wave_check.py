"""Exploratory training-set sensitivity check restricted to the second annotation wave."""
import numpy as np
from threadpoolctl import threadpool_limits
from common import arguments, AXES, OUT, PLAN, REPS, fit, solve, dump

def main():
    data,idx,rows,reps=arguments()
    ids,a,b,y=data[:4]
    sel=idx>=0
    ids,a,b,y,ix=ids[sel],a[sel],b[sel],y[sel],idx[sel]
    dev=ix>=5300
    with np.load(OUT/"direct_weights.npz") as f:s=f["global_strength"]
    offset=s[a]-s[b]
    assert dev.sum()==3484 and len(set(ids[dev]))==3310
    n,d=np.split(reps["N_D"]*4,2,axis=1)
    first=np.array([not row["id"].startswith("X") for row in rows])
    def score_desc(mask):
        active=n[mask]>0
        return dict(prompts=int(mask.sum()),n_positive=float(active.sum(1).mean()),
                    d_mean=float(d[mask][active].mean()),active_rate=dict(zip(AXES,active.mean(0).tolist())))
    dist={k:score_desc(q) for k,q in (("first",first),("second",~first))}
    for nm,lo,hi in [("first_train",0,1000),("second_train",1000,5000),("first_dev",5000,5300),("second_dev",5300,8610)]:
        dist[nm]=score_desc(np.isin(np.arange(len(n)),np.arange(lo,hi)))
    rng=np.random.default_rng(3529)
    def train(order):
        tr=np.isin(ix,order)
        assert tr.sum()>0 and not (dev&tr).any() and set(ix[tr])==set(order)
        return np.column_stack([fit.nll(y[dev],solve(a,b,y,offset,tr,dev,reps[k][ix],PLAN["ridge"])[0]) for k in REPS])
    whole=train(np.arange(1000,5000))
    losses=np.stack([train(rng.choice(np.arange(1000,5000),size=1000,replace=False)) for _ in range(20)])
    dif=whole-losses.mean(0)
    ci=fit.paired_intervals(ids[dev],dif)
    summary={k:dict(n1000=float(losses[:,:,i].mean()),n4000=float(whole[:,i].mean()),
         delta=float(dif[:,i].mean()),ci_fixed_fits=ci[:,i].tolist(),
         better_count=int((whole[:,i].mean()<losses[:,:,i].mean(axis=1)).sum())) for i,k in enumerate(REPS)}
    dump(OUT/"waves.json",dict(seed=3529,repetitions=20,order=REPS,stats=dist,second_only=summary,
                               train_subset_losses=losses.mean(1).tolist()))
    print(summary)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
