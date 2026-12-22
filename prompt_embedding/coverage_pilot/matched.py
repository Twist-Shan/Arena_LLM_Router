"""Match direct and inferred embeddings on the same annotated training and development votes."""
from labels import OUT,aligned,PLAN,REPS,fit,summarize,dump
from direct import solve
from threadpoolctl import threadpool_limits
import numpy as np
def main():
    data,idx,rows,reps=aligned()
    ids,a,b,y,_,x,_,folds,_,_=data
    part=idx>=0
    ids,a,b,y,x,idx,folds=ids[part],a[part],b[part],y[part],x[part],idx[part],folds[part]
    tr=(idx<1000)
    dev=~tr
    assert np.array_equal(folds>=0,tr)
    joined=np.column_stack(list(reps.values()))
    teacher={v["key"]:joined[i] for i,v in enumerate(rows[:1000]) if np.isfinite(joined[i]).all()}
    proxy,meta=fit.student(ids,x,tr,teacher)
    with np.load(OUT/"direct_weights.npz") as w:
        s=w["prior_strength"]
        np.testing.assert_array_equal(ids[dev].astype("S64"),w["dev_id"])
    o=s[a]-s[b]
    pred={"global":o[dev]}
    with np.load(OUT/"direct_predictions.npz") as p:
        for key,raw in zip(REPS,np.split(proxy,[10,20],axis=1)):
            pred["direct_"+key]=p[key+"_1000"]
            pred["inferred_"+key]=solve(a,b,y,o,tr,dev,raw,PLAN["direct_ridge"])[0]
    pairs=[("direct_"+k,"inferred_"+k) for k in REPS]
    res=summarize(ids[dev],y[dev],pred,pairs)
    dump(OUT/"same_votes.json",res)
    print(res["loss"],res["deltas"])
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
