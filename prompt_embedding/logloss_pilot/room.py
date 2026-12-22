"""Descriptive subgroups of held-out votes. Run after fit.py, never read response text."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import fit
from probe import solve


def reference(a, b, y, train, target):
    # Intercepts only, same unit ridge as embedding_pilot/probe.py.
    T, diag, d = fit.design((), {}, a, b, train)
    w = solve(T, diag, d, y[train], 1)
    m = len(w)
    pair = m * np.minimum(a,b) + np.maximum(a,b)
    n = np.bincount(pair[train], minlength=m*m)
    return w[a[target]] - w[b[target]], n[pair[target]]


def summarize(ids, y, trunc, counts, logits, ci):
    favorite = expit(np.abs(logits["global"]))
    groups = dict(all=np.ones(len(y), bool), fully_encoded=~trunc, truncated=trunc,
                  favorite_under_60=favorite < .60,
                  favorite_60_to_75=(favorite >= .60) & (favorite < .75),
                  favorite_at_least_75=favorite >= .75,
                  pair_under_10=counts < 10, pair_10_to_49=(counts>=10) & (counts<50),
                  pair_at_least_50=counts>=50)
    losses = {k:fit.nll(y, u) for k,u in logits.items()}
    pairs = [("plus_structure","global"), ("plus_structure","baseline"),
             ("plus_both","plus_structure")]
    if ci:
        pairs += [("stack","no_judge_stack")]
    dif = np.column_stack([losses[k]-losses[j] for k,j in pairs])
    change = np.column_stack([np.abs(expit(logits[k])-expit(logits[j])) for k,j in pairs])
    rows = {}
    for name, mask in groups.items():
        n = int(mask.sum())
        if n == 0:
            rows[name] = dict(votes=n)
            continue
        row = dict(votes=n, prompts=len(set(ids[mask])),
                   loss={k:float(v[mask].mean()) for k,v in losses.items()})
        if ci:
            intervals = fit.paired_intervals(ids[mask], dif[mask])
        for j, (new,old) in enumerate(pairs):
            delta = dict(delta_nll=float(dif[mask,j].mean()),
                         mean_abs_probability_change=float(change[mask,j].mean()))
            if ci:
                delta["paired_ci95"] = intervals[:,j].tolist()
            row[new+" minus "+old] = delta
        rows[name] = row
    for names in (list(groups)[1:3], list(groups)[3:6], list(groups)[6:]):
        assert sum(rows[k]["votes"] for k in names) == len(y)
        for key, value in rows["all"]["loss"].items():
            total = sum(rows[k]["votes"]*rows[k]["loss"][key] for k in names if rows[k]["votes"])
            assert abs(total/len(y)-value)<1.e-10
    return rows


def run():
    ids,a,b,y,_,_,trunc,tr,_ = fit.inputs()
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))
    conf = read(fit.OUT/"train_choice.json")
    ref = read(fit.OUT/"dev.json")
    prev = read(fit.LOCAL/"embedding_pilot/dev.json")
    keys = list(fit.SETTINGS)
    assert list(conf["base_settings"]) == keys
    with np.load(fit.OUT/"predictions.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"].astype(str))
        folds = f["folds"]
        np.testing.assert_array_equal(tr,folds>=0)
        logits = np.empty((len(y),len(keys)))
        logits[tr],logits[~tr] = f["train_logits"],f["dev_logits"]
    u = np.zeros(len(y))
    n = np.zeros(len(y),int)
    for k in range(-1,5):
        target = folds == k
        train = tr & ~target
        assert not set(ids[train]) & set(ids[target])
        u[target],n[target] = reference(a,b,y,train,target)
    result = {"definition": "Favorite probability from intercept-only Bradley-Terry; pair count unordered. Both fitted on the corresponding training partition. Truncated means >128 encoder tokens. Development CIs resample prompts 3000 times with fixed fits and no multiplicity correction. Training OOF uses raw predictors only. Subgroups are descriptive."}
    for split,mask in [("train_oof",tr),("dev",~tr)]:
        pred = {"global":u[mask]}
        for key in ["baseline","plus_structure","plus_both"]:
            pred[key] = logits[mask,keys.index(key)]
        if split == "dev":
            for key in ["stack","no_judge_stack"]:
                pred[key] = logits[mask]@np.array([conf["calibration"][key][j] for j in keys])
        rows = summarize(ids[mask], y[mask], trunc[mask], n[mask], pred, split=="dev")
        check = ref["loss"] if split=="dev" else conf["oof_raw_nll"]
        for key,value in rows["all"]["loss"].items():
            if key!="global":
                assert abs(check[key]-value)<1.e-10
        result[split] = rows
        print(split)
        for key,v in rows.items():
            if v["votes"]:
                print(key,v["votes"],np.round(list(v["loss"].values()),6),
                      np.round([v[p]["delta_nll"] for p in v if " minus " in p],6))
    assert abs(result["dev"]["all"]["loss"]["global"]-prev["metrics"]["global"]["nll"])<1.e-10
    fit.dump_json(fit.OUT/"room.json",result)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
