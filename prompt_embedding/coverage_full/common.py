"""Load the two annotation waves and align the locked Arena prompt groups."""
import sys,json,csv
from pathlib import Path
import numpy as np
from s5 import OUT,ROOT,load,expand,AXES
HERE=Path(__file__).resolve().parent
from labels import get as previous, normalized,fit,read,sha,dump,summarize
from direct import solve
PRIOR=ROOT/"local"/"coverage_pilot"
PLAN=read(HERE/"plan.json")
SIZES=PLAN["training_sizes"]
REPS=PLAN["features"]
def lines(p):return [json.loads(line) for line in p.read_text(encoding="utf8").split("\n") if line]
def index():
    lock=read(OUT/"lock.json")
    assert lock["prev_lock"]==sha(PRIOR/"lock.json")
    assert all(sha(OUT/k)==v for k,v in lock["files"].items())
    old,_,_,_,hashes=previous()
    assert hashes==read(PRIOR/"labels.json")["hashes"]
    new=lines(OUT/"index.jsonl")
    records=old+new
    assert len({v["key"] for v in records})==8610==len({v["id"] for v in records})
    train=sorted((r for r in records if r["part"]=="train"),key=lambda r:r["rank"])
    dev=[r for r in records if r["part"]=="dev"]
    assert [r["rank"] for r in train]==list(range(1,5001))
    assert len(dev)==3610 and all(r["rank"] is None for r in dev)
    assert train[:1000]==old[:1000] and dev[:300]==old[1000:]
    reserved={r["id"] for name in ("calibration","audit") for r in lines(ROOT/"local"/(name+".jsonl"))}
    assert not reserved & {v["key"] for v in records}
    return train+dev

def context(rows):
    data=fit.load_data()
    ids,a,b,y,tag,x,shape,folds,_,_=data
    bykey={r["key"]:i for i,r in enumerate(rows)}
    index=np.array([bykey.get(pid,-1) for pid in ids])
    held=index<0
    use=(index>=0)&(index<5000)
    dev=index>=5000
    assert np.array_equal(folds<0,dev)
    assert held.sum()==26205 and use.sum()==5251 and dev.sum()==3808
    assert ((index>=5000)&(index<5300)).sum()==324 and (index>=5300).sum()==3484
    assert len(set(index[~held]))==8610 and not set(ids[dev])&set(ids[~dev])
    assert not set(ids[held])&set(bykey)
    return data,index

def sheet():
    rows=index()
    _,n0,d0,_,_=previous()
    codes={}
    hashes={f.name:sha(f) for f in [HERE/"plan.json",OUT/"lock.json",PRIOR/"labels.json"]}
    for j in range(1,75):
        expected={r["id"] for r in load(j)}
        f=OUT/f"labels_{j:02}.tsv"
        hashes[f.name]=sha(f)
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            k,n,d=line.split("\t")
            assert k in expected and k not in codes and len(n)==len(d)==10
            assert expand(n+"/"+d)==(n,d)
            codes[k]=(n,d)
        assert set(codes)>=expected
    assert len(codes)==7310
    more=[r for r in rows if r["id"] in codes]
    assert len(more)==7310 and all(r["id"].startswith("X") for r in more)
    nd=np.array([[[float(k) if k!="?" else np.nan for k in v] for v in codes[r["id"]]] for r in more])
    n,d=[np.vstack((old[:1000],nd[:4000,i],old[1000:],nd[4000:,i])) for i,old in enumerate((n0,d0))]
    for j,row in enumerate(rows):
        if row["id"] in codes:
            for raw,values in zip(codes[row["id"]],(n[j],d[j])):
                assert raw=="".join(str(int(k)) if np.isfinite(k) else "?" for k in values)
    assert np.array_equal(np.isnan(n),np.isnan(d)) and np.array_equal(n>0,d>0)
    return rows,dict(N=n/4,NxD=n*d/16,N_D=np.column_stack((n,d))/4),hashes

def arguments():
    rows,reps,hashes=sheet()
    assert hashes==read(OUT/"annotations.json")["hashes"]
    data,idx=context(rows)
    return data,idx,rows,reps

def assemble():
    rows,reps,hashes=sheet()
    n,d=np.split(reps["N_D"]*4,2,axis=1)
    def stats(sub):
        return dict(n=len(n[sub]),complete=int(np.isfinite(n[sub]).all(1).sum()),unknown=int(np.isnan(n[sub]).sum()),
                    active=int((n[sub]>0).sum()),by_axis=dict(zip(AXES,(n[sub]>0).sum(0).tolist())),
                    difficulty_counts=[int((d[sub]==v).sum()) for v in (1,2,3,4)])
    desc={"train":stats(slice(0,5000)),"dev":stats(slice(5000,None)),"added_dev":stats(slice(5300,None))}
    dump(OUT/"annotations.json",dict(axes=AXES,hashes=hashes,stats=desc))
    with (OUT/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["anonymous_id","split","train_rank","wave","source"]+[v+"_"+k for v in ("N","D","NxD") for k in AXES])
        for j,r in enumerate(rows):
            w.writerow([r["id"],r["part"],r["rank"],2 if r["id"].startswith("X") else 1,"AI"]+
                       ["?" if np.isnan(v) else int(v) for z in (n[j],d[j],n[j]*d[j]) for v in z])
    np.savez(OUT/"embeddings.npz",ids=np.array([r["id"] for r in rows]),**reps)
    print(desc,flush=True)

def external(data,idx):
    ids,a,b,y=data[:4]
    held=idx<0
    T,diag,_=fit.design((),{},a,b,held)
    return fit.ridge(T,diag,np.ones(len(diag)),y[held],np.zeros(len(diag)))

def reference(data,dev):
    ids=data[0]
    with np.load(fit.OUT/"semantic_gap_weights.npz") as f:
        np.testing.assert_array_equal(f["dev_id"],ids[dev].astype("S64"))
        ref=f["logits"]
    np.testing.assert_allclose(fit.nll(data[3][dev],ref).mean(),.6361744543796579,atol=1e-9,rtol=0)
    return ref

def grouped(ids,y,pred,pairs,new):
    assert new.sum()==3484
    return {group:summarize(ids[m],y[m],{k:v[m] for k,v in pred.items()},pairs)
        for group,m in (("all",np.ones(len(ids),bool)),("new",new),("previous",~new))}
if __name__=="__main__":assemble()
