"""Reproduce saved development predictions and decompose accuracy changes.

Run after arena_tags.py. Reuse the recorded inner-split penalty choices.
Reads local feature and vote files only, and does not fit or assess test votes.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits

LOCAL = Path(__file__).resolve().parent / "local"


def load():
    raw = LOCAL / "private"
    with (raw / "votes.jsonl").open(encoding="utf-8") as f:
        by_id = {v["battle"]: v for v in map(json.loads, f) if v["split"] in ("train", "dev")}
    data = []
    with (raw / "arena_features.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            vote = by_id.pop(row["battle"], None)
            if vote is None:
                continue
            assert row["id"] == vote["id"]
            data.append((vote, row["features"]))
    assert not by_id
    return data


def fit_predictions(data, saved):
    train = np.array([v["split"] == "train" for v, _ in data])
    dev = ~train
    assert train.sum() == saved["n_train"] and dev.sum() == saved["n_dev"]
    group = np.array([v["id"] for v, _ in data])
    assert not set(group[train]) & set(group[dev])
    models = sorted({v[k] for v, _ in data if v["split"] == "train" for k in ["a", "b"]})
    idx = {m:i for i,m in enumerate(models)}
    a,b = (np.array([idx[v[k]] for v,_ in data]) for k in ("a","b"))
    y = np.array([v["y"] for v,_ in data],float)
    columns = {k: np.array([t[k] for _,t in data],float) for k in data[0][1]}
    columns["count"] = sum(columns[k] for k in saved["metrics"]["seven"]["features"])
    for i in range(8):
        columns[f"bucket_{i}"] = (columns["count"] == i).astype(float)
    predictions = {}
    for name, rec in saved["metrics"].items():
        xx = [np.ones(len(data))]
        for key in rec["features"]:
            x = columns[key]
            xx.append((x-x[train].mean())/x[train].std())
        X = np.column_stack(xx)
        d = X.shape[1]
        cols = np.c_[a[:,None]*d+np.arange(d), b[:,None]*d+np.arange(d)]
        M = csr_matrix((np.c_[X,-X].ravel(),cols.ravel(),np.arange(len(data)+1)*2*d),
                       shape=(len(data),len(models)*d))
        T = M[train]
        penalty = np.full(M.shape[1], rec["lambda_slope"] or 1., float)
        penalty[::d] = 1.
        def objective(w):
            u = T@w
            return (np.logaddexp(0,u).sum()-y[train]@u+0.5*w@(penalty*w),
                    T.T@(expit(u)-y[train])+penalty*w)
        opt = minimize(objective,np.zeros(M.shape[1]),jac=True,method="L-BFGS-B",
                       options={"ftol":1e-12,"maxiter":450})
        assert opt.success
        logit = M[dev]@opt.x
        loss = np.logaddexp(0,logit)-logit*y[dev]
        hit = ((logit>0)==y[dev])
        np.testing.assert_allclose([loss.mean(),hit.mean()],[rec["loss"],rec["accuracy"]],
                                   rtol=0,atol=1e-9)
        predictions[name] = (expit(logit),hit,loss)
    return predictions, group[dev]


def analyze(pred, group):
    gap = abs(pred["global"][0] - .5)
    subsets = {"all":gap>=0, "global_45_55":gap<=.05, "outside_45_55":gap>.05,
               "global_40_60":gap<=.1,"outside_40_60":gap>.1}
    pairs = [("seven","global"),("seven","count"),("seven","count_levels"),
             ("seven","closest_three"),("seven_plus_extra","seven")]
    report = {}
    for method,ref in pairs:
        p,hit,l = pred[method]
        q,old,m = pred[ref]
        changed = hit!=old  # binary, decisive votes only
        for key,use in subsets.items():
            n = int(use.sum())
            sw = changed & use
            fixed = ~changed & use
            correct = int((sw & hit).sum())
            wrong = int((sw & ~hit).sum())
            flips = int(sw.sum())
            assert correct-wrong == int(hit[use].sum()-old[use].sum())
            name = f"{method} vs {ref} | {key}"
            report[name] = dict(n=n, unique_prompts=int(len(np.unique(group[use]))),
                baseline_hits=int(old[use].sum()), method_hits=int(hit[use].sum()),
                switched=flips, kept=n-flips, corrected=correct, newly_wrong=wrong,
                switch_rate=flips/n, accuracy_when_switched=correct/flips if flips else None,
                baseline_accuracy=float(old[use].mean()),method_accuracy=float(hit[use].mean()),
                accuracy_change_pp=100*(correct-wrong)/n,
                mean_absolute_probability_change_pp=float(100*abs(p[use]-q[use]).mean()),
                total_logloss_reduction=float((m-l)[use].mean()),
                contribution_kept=float((m-l)[fixed].sum()/n),
                contribution_switched=float((m-l)[sw].sum()/n))
            if key=="all" or (method,ref)==("seven","global"):
                print(name,n,flips,correct,wrong,round(100*old[use].mean(),3),round(100*hit[use].mean(),3),
                      "change",round(100*(correct-wrong)/n,3),
                      "probmove",round(100*abs(p[use]-q[use]).mean(),3),
                      "loss kept/switch", round((m-l)[fixed].sum()/n,6),round((m-l)[sw].sum()/n,6))
    # Resample whole prompt groups, conditional on fitted routers.
    # Use the same prompt draw across methods, including for the aggregate.
    for key,use in subsets.items():
        _,g = np.unique(group[use],return_inverse=True)
        sizes=np.bincount(g)
        totals=np.column_stack([np.bincount(g,weights=pred[k][1][use].astype(float)
                    -pred[j][1][use].astype(float)) for k,j in pairs])
        gen=np.random.default_rng(5741)
        draws=np.empty((3000,len(pairs)))
        for i in range(len(draws)):
            sample=gen.integers(len(sizes),size=len(sizes))
            draws[i]=100*totals[sample].sum(0)/sizes[sample].sum()
        for (method,ref),interval in zip(pairs,np.quantile(draws,[.025,.975],axis=0).T):
            name=f"{method} vs {ref} | {key}"
            report[name]["accuracy_change_pp_95"]=interval.tolist()
    return report


if __name__=="__main__":
    with threadpool_limits(1):
        pred, groups = fit_predictions(load(),json.loads((LOCAL/"tag_dev.json").read_text()))
    report = analyze(pred, groups)
    (LOCAL/"accuracy_breakdown.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
