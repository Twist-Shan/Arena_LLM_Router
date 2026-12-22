"""Post-hoc control for the applicability signal. Also reconstruct the direct fit in dual form."""
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from aggregate import OUT, dump, inputs, read
from compare import describe,fit,PLAN

def heldout(ids,a,b,y,prior,features,lam):
    # w = X' (y - sigmoid(prior + Xw)) / lambda
    # Refit for each prompt. K includes the model incidence dot product.
    result=np.zeros(len(y))
    contrast=np.eye(52)[a]-np.eye(52)[b]
    pair=contrast@contrast.T
    for key in np.unique(ids):
        test=ids==key
        tr=~test
        mu=np.nanmean(features[tr],axis=0)
        z=np.nan_to_num(features-mu,nan=0.)
        std=np.sqrt((z[tr]**2).mean(0))
        keep=std>1.e-9
        z=z[:,keep]/std[keep]*np.sqrt(10/keep.sum())
        kernel=(z@z.T)*pair/lam
        block=kernel[tr][:,tr]
        offset=prior[tr]
        target=y[tr]
        delta=np.zeros(tr.sum())
        for _ in range(80):
            r=target-expit(offset+delta)
            nxt=block@r
            if np.max(abs(delta-nxt))<1.e-11:break
            delta=nxt
        else:raise RuntimeError("Fixed point failed to converge")
        result[test]=prior[test]+kernel[test][:,tr]@r
    return result

def main():
    ids,keys,n,_,d,reps,hashes=inputs()
    meta=read(OUT/"direct.json")
    assert hashes==read(OUT/"labels.json")["hashes"]
    with np.load(OUT/"direct_oof.npz") as raw:
        labels,a,b,y=[raw[k] for k in ("prompt_ids","a","b","y")]
        pos=np.array([ids.index(i) for i in labels])
        lam=PLAN["direct_lambda"]
        base=raw["external_s"][a]-raw["external_s"][b]
        def predict(X):
            return heldout(labels,a,b,y,base,X[pos],lam)
        preds={k:predict(z) for k,z in reps.items()}
        for k,v in preds.items():
            np.testing.assert_allclose(v,raw[f"prior_{lam}_{k}"],rtol=0,atol=3.e-7)
            np.testing.assert_allclose(fit.nll(y,v).mean(),meta["main"]["loss"][k],atol=1e-8,rtol=0)
    binary=np.where(np.isnan(n),np.nan,(n>0).astype(float))
    simple=predict(np.column_stack([n,binary]))
    report=describe(labels,y,{"N":preds["N"],"N_binary":simple,"N_D":preds["N_D"]})
    print("Dual fits verified, binary control",report["loss"],flush=True)
    # Shuffle on unique prompts and only within an axis and its original necessity level.
    groups=[(j,np.flatnonzero(n[:,j]==r)) for j in range(10) for r in range(1,5)]
    rng=np.random.default_rng(1879)
    random=[]
    real=report["loss"]["N_D"]
    for _ in range(399):
        shuffled=d.copy()
        for j,rows in groups:
            shuffled[rows,j]=rng.permutation(d[rows,j])
        random.append(float(fit.nll(y,predict(np.column_stack([n,shuffled]))).mean()))
    worse=int((np.asarray(random)<=real).sum())
    report["shuffle"]={"seed":1879,"n":len(random),"shuffled_as_good_or_better":worse,
            "median":float(np.median(random)),"quantiles":np.quantile(random,[.025,.975]).tolist(),
            "distinct_cells_eligible":sum(len(rows) for j,rows in groups if len(set(d[rows,j]))>1)}
    print(report["shuffle"],flush=True)
    dump(OUT/"ablation.json",report)
    np.savez(OUT/"shuffle.npz",risk=random)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
