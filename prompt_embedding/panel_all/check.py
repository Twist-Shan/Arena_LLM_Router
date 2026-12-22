"""Independent check of the single-pass panel, raw means, tied percentiles and paired comparisons."""
import csv,json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from assemble import OUT,OLD,cfg,axes,ids,names,load,read,sha
sys.path.insert(0,str(OUT.parents[1]))
from panel5000 import evaluate as previous

def direct(x):
    count=np.isfinite(x).sum(axis=0)
    raw=np.nansum(x,axis=0)/4.
    ranks=np.zeros_like(raw)
    for j in range(3):
        for d in range(10):
            obs=np.isfinite(x[j,:,d])
            a=x[j,obs,d].astype(int)
            freq=np.bincount(a,minlength=5)
            before=freq.cumsum()-freq
            # Midrank minus 1, by category counts. No rankdata call.
            ranks[obs,d]+=(before[a]+(freq[a]-1)*.5)/(len(a)-1)
    return [np.divide(z,count,out=np.full(z.shape,np.nan),where=count>0) for z in (raw,ranks)]

def check_table(path,expected,labels):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=csv.reader(f)
        head=next(rows)
        assert head[-10:]==axes
        count=0
        for i,row in enumerate(rows):
            j=i%len(labels)
            index=i//len(labels)
            assert row[0]==ids[index] and row[1]==labels[j]
            expected_row=expected[j,index]
            vals=np.array([np.nan if v=="?" else float(v) for v in row[-10:]])
            assert np.array_equal(np.isnan(vals),np.isnan(expected_row))
            assert not (np.abs(vals-expected_row)>1.e-12).any()
            count+=1
    assert count==len(ids)*len(labels)

def main():
    s,orig,receipts=load()
    assert not (orig=="pending").any() and (orig=="prior_5000").sum()==15000
    audit=read(OUT/"audit.json")
    assert audit["panel"]==sha(OUT/"panel.npz") and audit["ledger"]==sha(OUT/"calls.jsonl")
    assert len(receipts)==audit["calls"]
    assert audit["valid_new"]+audit["filtered"]==74853
    with np.load(OUT/"panel.npz") as panel:
        assert panel["ids"].tolist()==ids and panel["axes"].tolist()==axes
        np.testing.assert_array_equal(s,panel["scores"])
        np.testing.assert_array_equal(orig,panel["origin"])
    with np.load(OLD/"panel.npz") as panel:np.testing.assert_array_equal(panel["scores"],s[:,:5000])
    check_table(OUT/"scores.csv",s,names)
    index=[json.loads(r) for r in (OUT/"index.jsonl").read_text(encoding="utf8").splitlines()]
    assert ids==[v["id"] for v in index]
    assert all(v["part"]=="train" and v["rank"]==i+1 for i,v in enumerate(index))
    data,lookup=previous.inputs()
    tr=data[7]>=0
    assert {v["key"] for v in index}==set(data[0][tr]) and len(set(data[0][tr]))==29951
    assert all(r["key"]==lookup[r["id"]] for r in index[:5000])
    dev=data[0][~tr];y=data[3][~tr]
    assert not set(dev).intersection(data[0][tr]) and len(set(dev))==3610
    results=OUT/"evaluation"
    report=read(results/"loss.json")
    assert report["sizes"]==cfg["sizes"]
    rows=[]
    for n in cfg["sizes"]:
        p=(OLD if n<=5000 else OUT)/f"targets_{n}.npz"
        with np.load(p) as f:
            assert f["ids"].tolist()==ids[:n]
            raw,rank=direct(s[:,:n])
            for kind,expected in [("raw",raw),("rank",rank)]:
                np.testing.assert_allclose(f[kind],expected,atol=1.e-12,rtol=0,equal_nan=True)
        a,b=[report["loss"][f"{k}_{n}"] for k in ("raw","rank")]
        pair=report["deltas"][f"rank_{n} minus raw_{n}"]
        base=report["loss"]["shared"]
        changes=[]
        for k in ("raw","rank"):
            prev=report["deltas"].get(f"{k}_{n} minus {k}_5000") if n>5000 else None
            changes.extend([prev["delta"],*prev["ci"]] if prev else [None,None,None])
        rows.append([n,a,b,pair["delta"],*pair["ci"],base,a-base,b-base,*changes,int(np.isnan(raw).sum()),int(n==29951)])
    check_table(OUT/"embeddings.csv",np.stack([raw,rank]),["raw","rank"])
    with np.load(results/"loss_predictions.npz") as f,np.load(OLD/"evaluation"/"loss_predictions.npz") as old:
        np.testing.assert_array_equal(f["dev_id"],dev.astype("S64"))
        for k in old.files:np.testing.assert_array_equal(f[k],old[k])
        losses={k:np.logaddexp(0.,-(2*y-1)*f[k]) for k in report["loss"]}
    for k,v in losses.items():
        np.testing.assert_allclose(v.mean(),report["loss"][k],atol=1.e-12,rtol=0)
    diffs={k:losses[k.split(" minus ")[0]]-losses[k.split(" minus ")[1]] for k in report["deltas"]}
    intervals=previous.e.fit.paired_intervals(dev,np.column_stack(list(diffs.values()))).T
    for i,(k,v) in enumerate(diffs.items()):
        np.testing.assert_allclose(v.mean(),report["deltas"][k]["delta"],atol=1.e-12,rtol=0)
        np.testing.assert_allclose(intervals[i],report["deltas"][k]["ci"],atol=1.e-12,rtol=0)
    # Include the direct 10k to full-data comparison, in addition to sequential changes.
    comparisons=[(m,n,old_n) for n in (10000,20000,29951) for old_n in (5000,10000,20000)
                 if old_n<n for m in ("raw","rank")]
    changes=np.column_stack([losses[f"{m}_{n}"]-losses[f"{m}_{p}"] for m,n,p in comparisons])
    bounds=previous.e.fit.paired_intervals(dev,changes).T
    with (OUT/"changes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","new_n","reference_n","new_minus_reference","low95","high95"])
        for (m,n,p),d,ci in zip(comparisons,changes.T,bounds):
            existing=report["deltas"].get(f"{m}_{n} minus {m}_{p}")
            if existing:
                np.testing.assert_allclose([d.mean(),*ci],[existing["delta"],*existing["ci"]],atol=1.e-12,rtol=0)
            w.writerow([m,n,p,d.mean(),*ci])
    with (OUT/"curve.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["n","raw","rank","rank_minus_raw","low95","high95","baseline","raw_minus_baseline","rank_minus_baseline",
                    "raw_minus_raw5000","raw_low95","raw_high95","rank_minus_rank5000","rank_low95","rank_high95","missing_coordinates","primary"])
        w.writerows(rows)
    print("Verified all scoring records, nested prompts, percentiles, frozen predictions and",len(diffs),"paired contrasts.")
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
