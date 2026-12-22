"""Training-only diagnostic. Input tags are Arena's, not the proposed new rubric."""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scale_pilot"))
from if_cv import COMMON, LOCAL, fit, load_data

NAMES = COMMON + ["if_score"]
PAIRS = [("problem_solving", "math"), ("creativity", "creative_writing"),
         ("specificity", "if_score")]


def summarize(ids, data):
    rows = []
    for first, second in PAIRS:
        x = data[:, NAMES.index(first)].astype(int)
        z = data[:, NAMES.index(second)]
        z = (z >= (4 if second == "if_score" else 1)).astype(int)
        counts = np.bincount(2*x + z, minlength=4)
        rows.append(dict(first=first, second=second, neither=int(counts[0]),
                         second_only=int(counts[1]), first_only=int(counts[2]),
                         both=int(counts[3])))
        assert counts.sum() == len(ids)
    return rows


def cv(dataset, penalty):
    ids, folds, a, b, y, base, score = dataset
    data = np.column_stack([base, score])
    assert data.shape == (len(ids), len(NAMES)) and set(folds) == set(range(5))
    columns = {"seven": NAMES[:7], "all": NAMES}
    for name in NAMES:
        columns["without_" + name] = [k for k in NAMES if k != name]
    for name in NAMES[7:]:
        columns["add_" + name] = NAMES[:7] + [name]
    pred = {}
    for label, names in columns.items():
        x = data[:, [NAMES.index(c) for c in names]]
        preds = np.full((len(ids), 2), np.nan)
        for i in range(5):
            train = folds != i
            assert not set(ids[train]).intersection(ids[~train])
            assert set(np.r_[a[train],b[train]]) == set(np.r_[a,b])
            preds[~train] = fit(x, a, b, y, train, 1, penalty)
        assert np.isfinite(preds).all()
        pred[label] = preds

    # Lower NLL is better. Positive gains represent an improvement after including a tag.
    comparisons = {"partial_" + k: ("without_"+k,"all") for k in NAMES}
    comparisons.update({"extra_"+k: ("seven","add_"+k) for k in NAMES[7:]})
    comparisons["extra_three"] = ("seven","all")
    diff = np.column_stack([pred[u][:,0]-pred[v][:,0] for u,v in comparisons.values()])
    _, groups = np.unique(ids, return_inverse=True)
    sizes = np.bincount(groups)
    totals = np.column_stack([np.bincount(groups,weights=c) for c in diff.T])
    rng = np.random.default_rng(6571)
    draws = []
    for _ in range(2000):
        sample = rng.integers(len(sizes),size=len(sizes))
        draws.append(totals[sample].sum(axis=0)/sizes[sample].sum())
    intervals = np.quantile(draws,[0.025,0.975],axis=0)
    results = {}
    for i, (key, (u, v)) in enumerate(comparisons.items()):
        results[key] = dict(base=u, augmented=v, nll_gain=float(diff[:,i].mean()),
                            interval=intervals[:,i].tolist(),
                            fold_gains=[float(diff[folds==f,i].mean()) for f in range(5)],
                            accuracy_pp=float(100*(pred[v][:,1]-pred[u][:,1]).mean()))
    return dict(penalty=penalty, n=len(ids), groups=len(sizes), cross_tabs=summarize(ids,data),
                nll={k:float(x[:,0].mean()) for k,x in pred.items()}, gains=results)


if __name__ == "__main__":
    target = LOCAL / "dimension_selection"
    target.mkdir(exist_ok=True, parents=True)
    data = load_data()
    with threadpool_limits(limits=1):
        for strength in (300,100,1000):
            report = cv(data,strength)
            (target / f"tags_{strength}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
            print(strength, {k:round(x["nll_gain"],6) for k,x in report["gains"].items()}, flush=True)
