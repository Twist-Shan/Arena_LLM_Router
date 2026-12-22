"""Collect immutable AI rating sheets and check alignment against the prompt-only ballots."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
from score import BASE as OUT,AXES,expand,load
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCAL=ROOT/"local"
sys.path.insert(0,str(ROOT/"difficulty_pilot"))
from aggregate import inputs as old_inputs
from compare import normalized,fit
from packets import read,sha,lines
PLAN=read(HERE/"plan.json")
SIZES=PLAN["sizes"]
REPS=PLAN["representations"]

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")

def index():
    lock=read(OUT/"lock.json")
    assert all(sha(OUT/f)==v for f,v in lock["files"].items())
    rows=lines(OUT/"index.jsonl")
    assert len({r["key"] for r in rows})==len({r["id"] for r in rows})==1300
    train=sorted([v for v in rows if v["part"]=="train"],key=lambda v:v["rank"])
    dev=[v for v in rows if v["part"]=="dev"]
    assert len(dev)==PLAN["direct_validation"] and all(v["rank"] is None for v in dev)
    assert [v["rank"] for v in train]==list(range(1,max(SIZES)+1))
    assert [v["key"] for v in train[:100]]==[v["sha256"] for v in lines(LOCAL/"open100"/"sample_index.jsonl")]
    reserved={v["id"] for s in ("audit","calibration") for v in lines(LOCAL/(s+".jsonl"))}
    assert not reserved & {r["key"] for r in rows}
    return train+dev

def get():
    records=index()
    byid={}
    hashes={k:sha(HERE/k) for k in ("guide.txt","plan.json")}
    hashes["lock.json"]=sha(OUT/"lock.json")
    for c in "ABCDEFGHIJKLM":
        valid={x["id"] for x in load(c)}
        f=OUT/f"scores_{c}.tsv"
        hashes[f.name]=sha(f)
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            pid,n,d=line.split("\t")
            assert pid not in byid and pid in valid and len(n)==len(d)==10
            assert expand(n+"/"+d)==(n,d)
            byid[pid]=(n,d)
        assert valid<=set(byid)
    assert set(byid)=={v["id"] for v in records}
    mat=np.array([[[np.nan if a=="?" else float(a) for a in v] for v in byid[r["id"]]] for r in records])
    n,d=mat[:,0],mat[:,1]
    assert np.array_equal(np.isnan(n),np.isnan(d))
    reps=dict(N=n/4,NxD=(n*d)/16,N_D=np.column_stack([n,d])/4)
    assert list(reps)==REPS
    return records,n,d,reps,hashes

def main():
    rows,n,d,reps,hashes=get()
    oo,k,n0,_,d0,_,_=old_inputs()
    assert [k[v] for v in oo]==[v["key"] for v in rows[:100]]
    both=(n0>0)&(n[:100]>0)
    def compare(a,b,mask):
        gap=np.abs(a[mask]-b[mask])
        return dict(count=len(gap),exact=float((gap==0).mean()),mae=float(gap.mean()),gap2=float((gap>=2).mean()))
    old=dict(necessity=compare(n0,n[:100],np.isfinite(n0+n[:100])),
             difficulty_when_both_active=compare(d0,d[:100],both))
    count={}
    for part,subset in [("train",slice(0,1000)),("dev",slice(1000,None))]:
        a,b=n[subset],d[subset]
        count[part]=dict(prompts=len(a),complete=int(np.isfinite(a).all(1).sum()),
             unknown=int(np.isnan(a).sum()),applicable=int((a>0).sum()),
             count_by_axis=dict(zip(AXES,(a>0).sum(0).tolist())),
             d_hist=[int((b==i).sum()) for i in range(1,5)])
    dump(OUT/"labels.json",dict(hashes=hashes,source="AI_single_pass",counts=count,old_100=old))
    np.savez(OUT/"embeddings.npz",ids=np.array([v["id"] for v in rows]),**reps)
    with (OUT/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["anonymous_id","split","train_rank","source"]+[prefix+"_"+k for prefix in ("N","D","NxD") for k in AXES])
        for i,v in enumerate(rows):
            w.writerow([v["id"],v["part"],v["rank"],"AI_single_pass"]+
                       ["?" if np.isnan(a) else int(a) for arr in (n[i],d[i],n[i]*d[i]) for a in arr])
    print(count,old,flush=True)

def aligned():
    rows,n,d,reps,hashes=get()
    assert hashes==read(OUT/"labels.json")["hashes"]
    data=fit.load_data()
    pid,a,b,y,tags,x,shape,folds,orig,names=data
    lookup={v["key"]:i for i,v in enumerate(rows)}
    idx=np.array([lookup.get(k,-1) for k in pid])
    assert np.all((folds>=0)[(idx>=0)&(idx<1000)]) and np.all((folds<0)[idx>=1000])
    assert set(idx[idx>=0])==set(range(1300))
    assert not set(pid[folds>=0])&set(pid[folds<0])
    return data,idx,rows,reps

def summarize(ids,y,pred,contrasts):
    assert all(len(u)==len(y) and np.isfinite(u).all() for u in pred.values())
    ll={k:fit.nll(y,v) for k,v in pred.items()}
    dif=np.column_stack([ll[k]-ll[j] for k,j in contrasts])
    ci=fit.paired_intervals(ids,dif)
    _,g=np.unique(ids,return_inverse=True)
    return dict(votes=len(y),prompts=len(set(ids)),loss={k:float(v.mean()) for k,v in ll.items()},
        prompt_equal={k:float((np.bincount(g,weights=v)/np.bincount(g)).mean()) for k,v in ll.items()},
        deltas={k+" minus "+j:dict(delta=float(dif[:,i].mean()),ci=ci[:,i].tolist()) for i,(k,j) in enumerate(contrasts)})

if __name__=="__main__":main()
