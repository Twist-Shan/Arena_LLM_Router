"""Rebuild the 8 x 5 x 200 x 10 panel from validated receipts. Never impute a missing request."""
import csv, hashlib, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from progress import PLAN, NAMES, OUT, ROOT, LEDGER, ledger, key, json
from prepare8 import sha, read

AX=list(PLAN["axes"])
MODELS=[d["id"] for d in PLAN["models"]]
IDS=read(OUT/"blind.json")["ids"]
M,R,N,D=len(MODELS),PLAN["rounds"],len(IDS),len(AX)
assert (M,R,N,D)==(8,5,200,10)
assert len(set(IDS))==200
manifest=read(OUT/"blind_manifest.json")
assert sha(OUT/"blind.json")==manifest["payload_sha256"]
assert sha(ROOT/"panel8"/"plan.json")==manifest["plan_sha256"]
with np.load(ROOT/"local"/"panel200"/"panel.npz",allow_pickle=False) as previous:
    assert previous["ids"].tolist()==IDS and previous["axes"].tolist()==AX

def read_scores(rows):
    scores=np.full((M,R,N,D),np.nan)
    have=np.zeros((M,R,N),bool)
    receipts=set()
    for d in rows:
        if not d.get("v"):continue
        model,r,i=key(d)
        m=NAMES.index(model)
        assert 1<=r<=R and 0<=i<N and not have[m,r-1,i],key(d)
        assert d["model"]==MODELS[m] and d["tag"]==PLAN["models"][m]["provider"]
        assert d["actual"]==MODELS[m] or d["actual"].startswith(MODELS[m]+"-")
        assert d["http"]==200 and d["receipt"] and d["receipt"] not in receipts
        assert re.fullmatch(r"[0-4?]{10}",d["v"]) and d["finish"]=="stop"
        receipts.add(d["receipt"])
        scores[m,r-1,i]=[np.nan if c=="?" else int(c) for c in d["v"]]
        have[m,r-1,i]=True
    return scores,have

def avg(a,axis):
    n=np.isfinite(a).sum(axis)
    return np.divide(np.nansum(a,axis),n,out=np.full(n.shape,np.nan),where=n>0)

def write_csv(name,header,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def show(vector):
    return ["?" if np.isnan(x) else f"{x:.12g}" for x in vector]

def main():
    rows=ledger()
    scores,have=read_scores(rows)
    blocked={(NAMES.index(d["m"]),d["r"]-1,d["i"]) for d in rows if d.get("finish")=="content_filter"}
    assert set(map(tuple,np.argwhere(~have)))==blocked, "Missing or conflicting attempts. No final files created."
    status=np.where(have,"returned","content_filter")
    np.savez_compressed(OUT/"panel.npz",models=MODELS,ids=IDS,axes=AX,scores=scores,returned=have)
    within=avg(scores,1)
    overall=avg(within,0)
    write_csv("scores.csv",["id","judge","round","status",*AX],
        ([pid,NAMES[m],r+1,status[m,r,i],*show(scores[m,r,i])] for i,pid in enumerate(IDS) for m in range(M) for r in range(R)))
    write_csv("counts.csv",["id","judge",*AX],
        ([pid,NAMES[m],*np.isfinite(scores[m,:,i]).sum(0)] for i,pid in enumerate(IDS) for m in range(M)))
    write_csv("caps.csv",["id","judge","max_tokens"],
        ([IDS[d["i"]],d["m"],d["limit"]] for d in rows if d.get("v") and d["r"]==1))
    write_csv("means.csv",["id","judge",*AX],
        ([pid,model,*show(block[i])] for i,pid in enumerate(IDS) for model,block in zip(NAMES+["all"],[*within,overall])))
    write_csv("embedding.csv",["id",*AX],([pid,*show(overall[i])] for i,pid in enumerate(IDS)))
    summary=dict(shape=list(scores.shape),panel=sha(OUT/"panel.npz"),ledger=sha(LEDGER),
        manifest=sha(OUT/"blind_manifest.json"),models={},attempts=len(rows),valid=int(have.sum()),
        failed=len(rows)-int(have.sum()),filtered=len(blocked),unique_receipts=len({d["receipt"] for d in rows if d.get("v")}),
        completed_cells=int(have.all(1).sum()),marked_unknown=int(np.isnan(scores[have]).sum()),
        missing_coordinates=int(np.isnan(scores).sum()),missing_means=int(np.isnan(overall).sum()),
        reported_usd=sum(d["cost"] for d in rows if d.get("bill")),
        fallback_usd=sum(d["cost"] for d in rows if not d.get("bill")),
        cost_scope="Recorded responses only, including failed responses. In-flight cancellations may be charged separately.")
    for j,name in enumerate(NAMES):
        all_m=[d for d in rows if d["m"]==name]
        valid=[d for d in all_m if d.get("v")]
        v=defaultdict(set)
        budgets=defaultdict(set)
        for d in valid:
            v[d["i"]].add(d["v"])
            budgets[d["i"]].add(d["limit"])
        info=dict(model=MODELS[j],actual=sorted({d["actual"] for d in valid}),provider=sorted({d["provider"] for d in valid}),
            valid=len(valid),unbilled_valid=sum(not d.get("bill") for d in valid),failed=len(all_m)-len(valid),
            usd=sum(d["cost"] for d in all_m),missing=int(np.isnan(scores[j]).sum()),
            identical_5=sum(len(a)==1 and bool(have[j,:,i].all()) for i,a in v.items()),
            complete_prompts=int(have[j].all(0).sum()),prompts_with_mixed_caps=sum(len(a)>1 for a in budgets.values()),
            caps={str(k):sum(k in a for a in budgets.values()) for k in sorted({d["limit"] for d in valid})},
            seconds_median=float(np.median([d["sec"] for d in valid])),
            **{k:sum(d.get(k,0) for d in all_m) for k in ("tin","tout","thought","cached","written")})
        summary["models"][name]=info
        print(name,info["valid"],"valid",info["identical_5"],"identical",info["missing"],"unknown",round(info["usd"],5),"USD")
    (OUT/"audit.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print({k:v for k,v in summary.items() if k!="models"})

if __name__=="__main__":
    main()
