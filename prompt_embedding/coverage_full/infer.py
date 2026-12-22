"""Inference on all train/dev votes from direct training labels only. Chunked kernel ridge with intercept."""
import numpy as np
import time
from scipy.linalg import cholesky,lapack
from threadpoolctl import threadpool_limits
from common import *
from proxy import tune

def predict(ids,x,tr,labels):
    lookup={pid:j for j,pid in enumerate(ids) if tr[j] and pid in labels}
    assert set(lookup)==set(labels)
    anchor=x[list(lookup.values())]
    target=np.stack([labels[k] for k in lookup])
    def kernel(mat):
        v=mat@anchor.T
        return (v+v*v)*.5
    h=kernel(anchor)
    h.flat[::len(h)+1]+=1.
    # With unpenalized intercept, upper block of augmented inverse = A-vv'/sum(v).
    factor=cholesky(h,lower=True,overwrite_a=True,check_finite=True)
    A,ok=lapack.dpotri(factor,lower=1,overwrite_c=1)
    assert ok==0
    for i in range(len(A)):A[i,i+1:]=A[i+1:,i]
    v=A.sum(axis=1)
    b=(v@target)/v.sum()
    alpha=A@(target-b)
    denom=np.diag(A)-v*v/v.sum()
    assert np.min(denom)>0
    loo=target-alpha/denom[:,None]
    del factor,A,h
    pred=np.empty((len(ids),target.shape[1]))
    for i in range(0,len(ids),1024):
        pred[i:i+1024]=kernel(x[i:i+1024])@alpha+b
    which={k:j for j,k in enumerate(lookup)}
    for j,k in enumerate(ids):
        if k in which:pred[j]=loo[which[k]]
    return np.clip(pred,0.,1.),dict(anchor=anchor,alpha=np.vstack([alpha,b]),anchor_id=np.array(list(lookup),dtype="S64"))

def one(data,idx,rows,reps,sz):
    ids,a,b,y,tags,x,shape,fold,_,_=data
    tr=fold>=0;dev=~tr
    Z=np.column_stack(list(reps.values()))
    ylab={v["key"]:Z[j] for j,v in enumerate(rows[:sz]) if np.isfinite(Z[j]).all()}
    assert set(ylab)<=set(ids[tr]) and not set(ylab)&set(ids[dev])
    z,params=predict(ids,x,tr,ylab)
    if sz==1000:
        other,_=fit.student(ids,x,tr,ylab)
        np.testing.assert_allclose(z,other,atol=1e-9,rtol=0)
    np.testing.assert_allclose(z[:,:10],z[:,20:30],atol=1.e-10,rtol=0)
    np.savez(OUT/f"kernel_{sz}.npz",**params)
    pos={pid:j for j,pid in enumerate(ids)}
    ev=np.array([pos[v["key"]] for v in rows[5000:]])
    assert dev[ev].all() and len(set(ev))==3610
    gold=Z[5000:]
    mask=np.isfinite(gold).all(axis=1)
    err=z[ev][mask]-gold[mask]
    measured=dict(anchors=len(ylab),eval_complete=int(mask.sum()),mae_N=float(abs(err[:,:10]).mean()*4),
              mae_D=float(abs(err[:,30:]).mean()*4))
    print(sz,measured,flush=True)
    return z,measured

def main():
    start=time.perf_counter()
    data,idx,rows,reps=arguments()
    ids,a,b,y,tags,x,shape,folds,_,_=data
    tr=folds>=0;dev=~tr
    base,_=fit.blocks(data,tr)
    base.pop("ten")
    with np.load(fit.OUT/"semantic_gap_weights.npz") as f:s=f["strength"]
    prior=s[a]-s[b]
    ref=reference(data,dev)
    with np.load(fit.OUT/"predictions.npz") as f:structure=f["dev_logits"][:,list(fit.SETTINGS).index("plus_structure")]
    g=external(data,idx)
    pred={"global":prior[dev],"shared":ref,"structure":structure}
    pairs=[];meta={}
    for sz in PLAN["proxy_sizes"]:
        z,meta[str(sz)]=one(data,idx,rows,reps,sz)
        np.savez(OUT/f"estimated_{sz}.npz",features=z)
        for k,val in zip(REPS,np.split(z,[10,20],axis=1)):
            use=(idx>=0)&(idx<sz)
            # Same training, dev votes, and strength prior as the direct representation.
            pred[f"matched_{k}_{sz}"]=solve(a,b,y,g[a]-g[b],use,dev,val,PLAN["ridge"])[0]
    with np.load(OUT/"direct_predictions.npz") as direct:
        for sz in PLAN["proxy_sizes"]:
            for k in REPS:
                pred[f"direct_{k}_{sz}"]=direct[f"{k}_{sz}"]
                pairs.append((f"direct_{k}_{sz}",f"matched_{k}_{sz}"))
    early=grouped(ids[dev],y[dev],pred,pairs,idx[dev]>=5300)
    dump(OUT/"matched.json",dict(**early,quality=meta))
    # Reuse verified fitted predictions for the unchanged 1,000-prompt prefix.
    with np.load(PRIOR/"proxy_predictions.npz") as f:
        np.testing.assert_array_equal(f["dev_id"],ids[dev].astype("S64"))
        for label in f.files:
            if label.endswith("_1000"):pred[label]=f[label]
    with np.load(PRIOR/"proxy_1000.npz") as f,np.load(OUT/"kernel_1000.npz") as g2:
        np.testing.assert_array_equal(f["anchor_id"],g2["anchor_id"])
        np.testing.assert_allclose(f["alpha"],g2["alpha"],atol=1e-9,rtol=0)
    params=dict(strength=s)
    for k,raw in zip(REPS,np.split(z,[10,20],axis=1)):
        extra,mu,scale,keep=normalized(raw,tr)
        for name,v in (("mu",mu),("scale",scale),("keep",keep)):params[k+"_"+name]=v
        for mode in ["solo","aug","shared"]:
            label=f"{mode}_{k}_5000"
            u,w=tune(y,a,b,tr,dev,base,extra,mode,s)
            pred[label]=u
            for field,val in w.items():params[label+"_"+field]=val
            pairs.append((label,dict(solo="global",aug="structure",shared="shared")[mode]))
            if f"{mode}_{k}_1000" in pred:pairs.append((label,f"{mode}_{k}_1000"))
            print(label,round(time.perf_counter()-start,1),flush=True)
    for k in REPS:
        pairs.extend([(f"matched_{k}_5000",f"matched_{k}_1000"),(f"shared_{k}_5000",f"direct_{k}_5000")])
    for mode in ("shared","solo","aug"):
        pairs+=[(f"{mode}_{k}_5000",f"{mode}_N_5000") for k in REPS[1:]]
    report=grouped(ids[dev],y[dev],pred,pairs,idx[dev]>=5300)
    np.savez(OUT/"proxy_weights.npz",**params)
    np.savez(OUT/"proxy_predictions.npz",**pred)
    dump(OUT/"proxy.json",dict(**report,quality=meta))
    print(report["all"]["loss"],flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
