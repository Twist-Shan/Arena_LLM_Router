"""Assemble one vote-blind rating per judge and prompt. Freeze only completed prefixes."""
import csv,json,hashlib,re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"local"/"panel_all"
OLD=OUT.parent/"panel5000"
def read(path):return json.loads(path.read_text(encoding="utf8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
cfg=read(HERE/"plan.json")
meta=read(OUT/"manifest.json")
assert sha(OUT/"index.jsonl")==meta["index_sha"]
assert sha(HERE/"plan.json")==meta["plan_sha"] and sha(OUT/"blind.json")==meta["blind_sha"]
ids=read(OUT/"blind.json")["ids"]
names=cfg["judges"]
axes=list(cfg["axes"])
models=[m["id"] for m in meta["models"]]
assert len(ids)==len(set(ids))==29951
assert cfg["previous_sha"]==sha(OLD/"panel.npz")
def records():
    path=OUT/"calls.jsonl"
    if path.is_file():
        # A live tail may still be completing.
        return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1] if line]
    return []
def load():
    a=np.full((3,29951,10),np.nan)
    origin=np.full((3,29951),"pending",dtype="U20")
    with np.load(OLD/"panel.npz",allow_pickle=False) as f:
        assert f["models"].tolist()[:3]==models and f["ids"].tolist()==ids[:5000] and f["axes"].tolist()==axes
        assert set(f["origin"].ravel())=={"prior_round1","new"}
        a[:,:5000]=f["scores"]
        origin[:,:5000]="prior_5000"
    rows=records()
    receipts=set()
    for d in rows:
        j=names.index(d["m"]);i=d["i"]
        assert d["r"]==1 and 5000<=i<29951 and d["model"]==models[j] and d["tag"]==meta["models"][j]["provider"]
        assert origin[j,i]=="pending",(names[j],i)
        if d["v"]:
            assert d["http"]==200 and d["finish"]=="stop" and d["actual"] in (models[j],) and re.fullmatch("[01234?]{10}",d["v"])
            assert d["receipt"] and d["receipt"] not in receipts
            receipts.add(d["receipt"])
            a[j,i]=[int(c) if c!="?" else np.nan for c in d["v"]]
            origin[j,i]="new"
        elif d.get("finish")=="content_filter" or d.get("err")=="refusal" or d.get("http")==403:
            origin[j,i]="filtered"
    return a,origin,rows

def avg(x):
    n=np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x,0),n,out=np.full(n.shape,np.nan),where=n>0)
def methods(x):
    raw=avg(x)/4.
    n=np.isfinite(x).sum(1,keepdims=True)
    assert (n>1).all()
    ranks=rankdata(x,axis=1,method="average",nan_policy="omit")
    rank=avg((ranks-1.)/(n-1.))
    np.testing.assert_array_equal(np.isnan(raw),np.isnan(rank))
    assert np.isfinite(raw).sum(0).min()>=2
    return raw,rank
def frozen_npz(path,**arrays):
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            assert set(f.files)==set(arrays)
            for k,v in arrays.items():np.testing.assert_array_equal(f[k],v)
    else:
        np.savez_compressed(path,**arrays)
def text(v):return "?" if not np.isfinite(v) else f"{v:.15g}"
def table(name,fields,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def run():
    a,origin,rows=load()
    waiting=np.flatnonzero((origin=="pending").any(0))
    ready=waiting[0] if len(waiting) else 29951
    print("Ready",ready,"remaining",int((origin=="pending").sum()),"calls",len(rows),"USD",round(sum(d["cost"] for d in rows),6))
    for j,m in enumerate(names):
        pending=np.flatnonzero(origin[j]=="pending")
        print(m,dict(Counter(origin[j].tolist())),pending[:5].tolist())
    for size in cfg["sizes"]:
        if size>ready:break
        raw,rank=methods(a[:,:size])
        if size<=5000:
            with np.load(OLD/f"targets_{size}.npz") as prev:
                assert prev["ids"].tolist()==ids[:size]
                np.testing.assert_array_equal(prev["raw"],raw)
                np.testing.assert_array_equal(prev["rank"],rank)
            continue
        frozen_npz(OUT/f"targets_{size}.npz",ids=ids[:size],axes=axes,raw=raw,rank=rank)
        print(size,"missing features",np.isnan(raw).sum())
    if ready<29951:return
    frozen_npz(OUT/"panel.npz",scores=a,ids=ids,axes=axes,models=models,origin=origin)
    table("scores.csv",["id","judge","source",*axes],
        ([pid,m,origin[j,i],*map(text,a[j,i])] for i,pid in enumerate(ids) for j,m in enumerate(names)))
    table("embeddings.csv",["id","method",*axes],
        ([pid,k,*map(text,x[i])] for i,pid in enumerate(ids) for k,x in [("raw",raw),("rank",rank)]))
    info=dict(judges={},inputs=sha(OUT/"manifest.json"),panel=sha(OUT/"panel.npz"),ledger=sha(OUT/"calls.jsonl"),
              sizes=cfg["sizes"],previous=15000,valid_new=int((origin=="new").sum()),filtered=int((origin=="filtered").sum()),
              calls=len(rows),unknown_per_axis=np.isnan(a).sum((0,1)).tolist(),absent_aggregate=np.isnan(raw).sum(0).tolist(),
              new_receipts_usd=sum(d["cost"] for d in rows if d.get("bill")),fallback_usd=sum(d["cost"] for d in rows if not d.get("bill")))
    for j,m in enumerate(names):
        subset=[r for r in rows if r["m"]==m]
        info["judges"][m]=dict(id=models[j],sources=dict(Counter(origin[j].tolist())),usd=sum(d["cost"] for d in subset),
              unknown=int(np.isnan(a[j]).sum()),attempts=len(subset),new_receipts=len({r["receipt"] for r in subset if r.get("v")}),
              failures=dict(Counter(str(r.get("http"))+" "+str(r.get("err"))+" "+str(r.get("finish")) for r in subset if not r.get("v"))))
    (OUT/"audit.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
if __name__=="__main__":run()
