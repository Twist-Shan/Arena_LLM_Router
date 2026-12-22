"""IF score vs IF>=4 using the same other nine inputs, data split and frozen penalty."""
import json
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits
from accuracy_breakdown import load, LOCAL


def run():
    rows = load()
    saved = json.loads((LOCAL / "tag_dev.json").read_text(encoding="utf-8"))
    cfg = saved["metrics"]["seven_plus_extra"]
    train = np.array([r["split"] == "train" for r,_ in rows])
    dev = ~train
    assert train.sum() == saved["n_train"] and dev.sum() == saved["n_dev"]
    models = sorted({v[k] for v,_ in rows if v["split"] == "train" for k in ("a","b")})
    idx = {m:i for i,m in enumerate(models)}
    a,b = (np.array([idx[v[k]] for v,_ in rows]) for k in ("a","b"))
    y = np.array([v["y"] for v,_ in rows],float)
    labels=y[train]
    ids = np.array([v["id"] for v,_ in rows])
    assert not set(ids[train]) & set(ids[dev])
    assert cfg["features"][-1]=="if_score"
    X=np.array([[t[k] for k in cfg["features"]] for v,t in rows],float)

    def predict(binary):
        features=X.copy()
        if binary:
            features[:,-1] = features[:,-1]>=4
        Z=(features-features[train].mean(0))/features[train].std(0)
        design=np.column_stack((np.ones(len(rows)),Z))
        d=design.shape[1]
        cols=np.c_[a[:,None]*d+np.arange(d),b[:,None]*d+np.arange(d)]
        M=csr_matrix((np.c_[design,-design].ravel(),cols.ravel(),np.arange(len(rows)+1)*2*d),
                     shape=(len(rows),d*len(idx)))
        T=M[train]
        reg=np.full(M.shape[1],cfg["lambda_slope"],float)
        reg[::d]=1.
        def value(w):
            u=T@w
            return np.logaddexp(0,u).sum()-labels@u+.5*w@(reg*w),T.T@(expit(u)-labels)+reg*w
        opt=minimize(value,np.zeros(M.shape[1]),jac=True,method="L-BFGS-B",
                     options={"ftol":1e-12,"maxiter":450})
        assert opt.success
        u=M[dev]@opt.x
        return np.column_stack((np.logaddexp(0,u)-y[dev]*u,(u>0)==y[dev]))

    graded,binary=predict(False),predict(True)
    np.testing.assert_allclose(graded.mean(0),[cfg["loss"],cfg["accuracy"]],atol=1e-9,rtol=0)
    diffs=graded-binary
    _,g=np.unique(ids[dev],return_inverse=True)
    sizes=np.bincount(g)
    totals=np.column_stack([np.bincount(g,weights=col) for col in diffs.T])
    rng=np.random.default_rng(5741)
    draws=[]
    for _ in range(3000):
        ix=rng.integers(len(sizes),size=len(sizes))
        draws.append(totals[ix].sum(0)/sizes[ix].sum())
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return dict(n_train=int(train.sum()),n_dev=int(dev.sum()),unchanged_features=cfg["features"][:-1],
                fixed_slope_penalty=cfg["lambda_slope"],dev_IF_distribution=dict(Counter(map(int,X[dev,-1]))),
                metrics={k:dict(score=graded[:,i].mean(),binary=binary[:,i].mean(),
                        difference=diffs[:,i].mean(),paired_interval=[lo[i],hi[i]])
                        for i,k in enumerate(["log_loss","accuracy"])},
                score_corrected=int((diffs[:,1]>0).sum()),score_new_errors=int((diffs[:,1]<0).sum()))


if __name__=="__main__":
    with threadpool_limits(1):
        report=json.dumps(run(),indent=2)
    (LOCAL/"if_score_check.json").write_text(report+"\n",encoding="utf-8")
    print(report)
