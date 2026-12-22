"""Describe Arena's released tags and check their offline value on development votes.

Uses the local split from prepare.py. No raw prompts or answers are needed.
Only tag summaries include the test partition. Fits and contrasts never use test outcomes.
Run with Python 3.12, numpy, scipy, pyarrow and threadpoolctl.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits

from prepare import DEFAULT, HERE, REVISION, digest, dump_json, dump_lines, split

SEVEN = ("specificity", "domain_knowledge", "complexity", "problem_solving",
         "creativity", "technical_accuracy", "real_world")
EXTRA = ("math", "creative_writing", "if_score")


def load(source, votes_path):
    with votes_path.open(encoding="utf8") as file:
        votes = {v["battle"]:v for v in map(json.loads,file)}
    assert len(votes) == 39095
    rows = []
    for file in sorted((source/"data").glob("train-*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(
                batch_size=4096, columns=["id","category_tag","is_code"]):
            for row in batch.to_pylist():
                if row["id"] not in votes:
                    continue
                v = votes.pop(row["id"])
                assert v["split"] == split(v["id"])
                c = row["category_tag"]
                tags = dict(c["criteria_v0.1"])
                assert set(tags) == set(SEVEN) and all(type(t)==bool for t in tags.values())
                tags.update(math=c["math_v0.1"]["math"],
                            creative_writing=c["creative_writing_v0.1"]["creative_writing"],
                            instruction=c["if_v0.1"]["if"], if_score=c["if_v0.1"]["score"],
                            code=row["is_code"])
                tags["count"] = sum(tags[k] for k in SEVEN)
                tags["hard"] = tags["count"] >= 6
                assert all(t is not None for t in tags.values())
                rows.append((v,tags))
    assert not votes
    return rows


def descriptive(rows):
    groups = defaultdict(list)
    counts = Counter()
    for v,t in rows:
        groups[v["id"]].append(t)
        counts.update(k for k in t if k not in ("count","if_score") and t[k])
    multi = [ts for ts in groups.values() if len(ts)>1]
    flips = {k:sum(len({t[k] for t in ts})>1 for ts in multi) for k in rows[0][1]}
    tables = {}
    for a,b in [("creativity","creative_writing"),("specificity","instruction"),
                ("problem_solving","math"),("technical_accuracy","code"),
                ("if_score","instruction")]:
        tables[a+" x "+b] = dict(Counter(f"{int(t[a])},{int(t[b])}" for _,t in rows))
    return dict(revision=REVISION,n=len(rows),unique=len(groups),positive=dict(counts),
                pct={k:round(100*v/len(rows),2) for k,v in counts.items()},
                hardness_distribution=dict(sorted(Counter(t["count"] for _,t in rows).items())),
                cross_tabs=tables, repeated_groups=len(multi), within_group_variation=flips,
                repeated_with_any_of_seven_varying=sum(
                    len({tuple(t[k] for k in SEVEN) for t in ts})>1 for ts in multi))


def probe(rows):
    # A small conditional BT diagnostic. Identical training/evaluation rows across designs.
    rows = [(v,t) for v,t in rows if v["split"] in ("train","dev")]
    models = sorted({v[m] for v,_ in rows if v["split"]=="train" for m in ("a","b")})
    ix = {m:i for i,m in enumerate(models)}
    a,b = [np.array([ix[v[m]] for v,_ in rows]) for m in ("a","b")]
    y = np.array([v["y"] for v,_ in rows], dtype=float)
    groups = np.array([v["id"] for v,_ in rows])
    train = np.array([v["split"]=="train" for v,_ in rows])
    dev = ~train
    assert train.sum()==31456 and dev.sum()==3808
    hold = train & np.array([int(digest("inner-8191-"+pid)[:10],16)%5==0 for pid in groups])
    fit = train & ~hold
    assert set(np.r_[a[fit],b[fit]])==set(range(len(ix)))
    assert not set(groups[train]).intersection(groups[dev])

    def design(keys, mask):
        X = np.asarray([[int(t["count"] == int(k[-1])) if k.startswith("bucket_") else t[k]
                         for k in keys] for _,t in rows],dtype=float)
        if keys:
            sd = X[mask].std(0)
            if min(sd) == 0:
                raise ValueError("Constant feature")
            X = (X-X[mask].mean(0))/sd
        X = np.column_stack((np.ones(len(y)), X))
        d = X.shape[1]
        col = np.concatenate((a[:,None]*d+np.arange(d),b[:,None]*d+np.arange(d)),axis=1)
        return csr_matrix((np.c_[X,-X].ravel(),col.ravel(),np.arange(len(y)+1)*2*d),
                          shape=(len(y),d*len(ix)))

    def predict(matrix, mask, target, lam, d):
        M=matrix[mask]
        labels=y[mask]
        reg=np.full(M.shape[1],lam,dtype=float)
        reg[::d]=1.0  # Same weak shrinkage for model intercepts in all designs.

        def value_grad(w):
            u=M@w
            loss=np.logaddexp(0,u).sum()-labels@u+0.5*w@(reg*w)
            return loss, M.T@(expit(u)-labels)+reg*w
        res=minimize(value_grad,np.zeros(M.shape[1]),jac=True,method="L-BFGS-B",
                     options={"ftol":1e-12,"maxiter":450})
        if not res.success:
            raise RuntimeError(res.message)
        u=matrix[target]@res.x
        return np.logaddexp(0,u)-y[target]*u, ((u>0)==y[target]).astype(float)

    # Eight centered indicators span seven directions, allowing arbitrary effects by count.
    specs={"global":(), "count":("count",), "count_levels":tuple(f"bucket_{i}" for i in range(8)),
           "closest_three":("domain_knowledge","problem_solving","creativity"), "seven":SEVEN,
           "extra":EXTRA, "seven_plus_extra":SEVEN+EXTRA}
    metrics, scores = {}, {}
    for name,keys in specs.items():
        d=1+len(keys)
        mat=design(keys,fit)
        cv={w:predict(mat,fit,hold,w,d)[0].mean()
            for w in ([1] if not keys else [10,30,100,300,1000,3000,10000])}
        lam=min(cv,key=cv.get)
        loss,acc=predict(design(keys,train),train,dev,lam,d)
        scores[name]=np.column_stack((loss,acc))
        metrics[name]=dict(features=keys,lambda_slope=lam if keys else None,
                           loss=float(loss.mean()),accuracy=float(acc.mean()))
        print(name,metrics[name],flush=True)

    contrasts=[("seven","count"),("seven","global"),("seven_plus_extra","seven"),
               ("seven_plus_extra","global"),("extra","global"),("count","global"),
               ("seven","count_levels"),("seven","closest_three"),("closest_three","global")]
    diffs=np.column_stack([scores[k]-scores[j] for k,j in contrasts])
    _,gid=np.unique(groups[dev],return_inverse=True)
    sizes=np.bincount(gid)
    totals=np.column_stack([np.bincount(gid,weights=c) for c in diffs.T])
    gen=np.random.default_rng(5741)
    estimates=[]
    for _ in range(3000):
        picked=gen.integers(len(sizes),size=len(sizes))
        estimates.append(totals[picked].sum(0)/sizes[picked].sum())
    result={}
    for i,(k,j) in enumerate(contrasts):
        result[k+" minus "+j]={
            col:dict(change=float(diffs[:,2*i+h].mean()),
                     interval=np.quantile(np.array(estimates)[:,2*i+h],[.025,.975]).tolist())
            for h,col in enumerate(("loss","accuracy"))}
    return dict(n_train=int(train.sum()),n_inner_hold=int(hold.sum()),n_dev=int(dev.sum()),
                n_dev_prompts=len(sizes),metrics=metrics,paired_intervals=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DEFAULT)
    parser.add_argument("--local",type=Path,default=HERE/"local")
    args=parser.parse_args()
    rows=load(args.source,args.local/"private/votes.jsonl")
    # Keep released features out of both the annotation UI and the judge payloads.
    dump_lines(args.local/"private/arena_features.jsonl",
               (dict(id=v["id"], battle=v["battle"], features={k:t[k] for k in SEVEN+EXTRA})
                for v,t in rows))
    dump_json(args.local/"tag_summary.json",descriptive(rows))
    with threadpool_limits(1):
        dump_json(args.local/"tag_dev.json",probe(rows))
