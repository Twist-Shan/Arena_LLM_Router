"""Audit exact support, metrics, and frozen policy values on local data."""
from context import P,OUT,ROOT,table,save,e,inputs,threadpool_limits
from prepare import DEFAULT,prompt_id,split,REVISION
from collections import Counter
from pathlib import Path
import csv,json
import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from scipy.stats import binomtest

def full_overlap(picks,glob):
    # Count additional same-prompt single turns independently of the winner.
    assert all(split(key)=="dev" and model!=glob for key,model in picks.items())
    paths=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(paths)==7
    matched=Counter()
    included=set()
    for path in paths:
        meta=DEFAULT/".cache/huggingface/download/data"/(path.name+".metadata")
        if meta.exists():assert meta.read_text().splitlines()[0]==REVISION
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=["model_a","model_b","full_conversation.list.element.user"]):
            for i,turn in enumerate(batch.column(2).to_pylist()):
                if not turn or len(turn)!=1:continue
                parts=turn[0]["user"]["content"] or []
                if not all(t["type"]=="text" and isinstance(t["text"],str) for t in parts):continue
                key=prompt_id("\n".join(t["text"] for t in parts))
                if key not in picks:continue
                included.add(key)
                pair={batch.column(0)[i].as_py(),batch.column(1)[i].as_py()}
                matched["all"]+=1
                if pair=={glob,picks[key]}:matched["direct"]+=1
                if glob in pair:matched["global"]+=1
                if picks[key] in pair:matched["router"]+=1
    assert included==set(picks)
    return {k:matched[k] for k in ["all","direct","global","router"]}

def verify():
    d=inputs()
    r=e.read(OUT/"report.json")
    p=r["policy"]
    names=d["names"]
    lookup={v:j for j,v in enumerate(names)}
    glob=lookup[p["global_model"]]
    with (P/"axis_scale"/"routes.csv").open(encoding="utf-8-sig") as f:
        decisions={v["prompt_digest"]:v["combined"] for v in csv.DictReader(f)}
    picks={k:v for k,v in decisions.items() if v!=names[glob]}
    assert len(picks)==p["router"]["changed"]
    with (OUT/"policy.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(decisions) and all(decisions[r["prompt_digest"]]==r["picks"] for r in rows)
    assert len(set(r["picks"] for r in rows))==p["router"]["selected"]
    with np.load(P/"axis_scale"/"mean_win.npz") as f:
        x=f["combined"]
        assert np.argmax(d["bt"])==glob
        np.testing.assert_allclose([x.max(1).mean(),x[:,glob].mean(),(x.max(1)-x[:,glob]).mean()],
             [p["router"]["average_win"],p["baseline"]["average_win"],p["router"]["diff_vs_global"]],rtol=0,atol=1e-12)
    votes=[v for v in map(json.loads,(P/"private"/"votes.jsonl").read_text(encoding="utf8").splitlines()) if v["split"]=="dev"]
    hits=[v for v in votes if v["id"] in picks and {v["a"],v["b"]}=={picks[v["id"]],names[glob]}]
    assert len(hits)==p["direct_votes"]
    assert sum((v["a"] if v["y"] else v["b"])==picks[v["id"]] for v in hits)==p["direct_router_wins"]
    y=d["y"]
    for k in ("global","combined","shared"):
        prob=expit(d["logits"][k])
        calc=-np.log(np.where(y==1,prob,1.-prob))
        np.testing.assert_allclose(calc.mean(),r["heldout"]["losses"][k],rtol=0,atol=1e-12)
    risk=d["logits"]
    dif=np.c_[e.fit.nll(y,risk["combined"])-e.fit.nll(y,risk["global"]),
              ((risk["combined"]>0)==y).astype(float)-((risk["global"]>0)==y)]
    observed=r["heldout"]["all"]
    np.testing.assert_allclose(e.fit.paired_intervals(d["ids"],dif).T,[observed["loss_ci"],observed["accuracy_ci"]],rtol=0,atol=1e-12)
    # Independent exact shuffle check, using pair-wise blocks rather than the analytic formula.
    ids=d["first"]
    blocks={}
    for j in ids:
        k=tuple(sorted([d["a"][j],d["b"][j]]))
        blocks.setdefault(k,[]).append(j)
    ll,acc,n=0.,0.,0
    for (a,b),idx in blocks.items():
        if len(idx)<2:continue
        u=d["U"][idx,a]-d["U"][idx,b]
        label=np.where(d["a"][idx]==a,y[idx],1-y[idx])
        ll+=np.mean(e.fit.nll(label[:,None],u),axis=1).sum()
        acc+=np.mean(label[:,None]==(u>0),axis=1).sum()
        n+=len(idx)
    assert n==r["same_pair_shuffle"]["prompts"]
    np.testing.assert_allclose([ll/n,acc/n],[r["same_pair_shuffle"][k] for k in ["shuffled_loss","shuffled_accuracy"]],atol=1e-12,rtol=0)
    check=full_overlap(picks,names[glob])
    check["observed_matches"]=len(hits)
    check["observed_unique_matches"]=len({v["id"] for v in hits})
    check["verified_prompts"]=len(decisions)
    check["verified_tickets"]=len(y)
    save("audit.json",check)
    print(check)
if __name__=="__main__":
    with threadpool_limits(1):verify()
