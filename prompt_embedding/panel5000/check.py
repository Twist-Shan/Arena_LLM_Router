"""Rebuild rank targets and losses independently. Export the compact table for the learning curves."""
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from assemble import OUT,OLD,cfg,axes,ids,names,load,read,sha
from evaluate import inputs,e

def independent(s):
    # Each item's midrank is determined by counts in the ordered categories 0..4.
    valid=np.isfinite(s)
    n=valid.sum(axis=0)
    sums=np.nansum(s,axis=0)
    pct=np.zeros(s.shape[1:])
    for j in range(3):
        for d in range(10):
            keep=valid[j,:,d]
            v=s[j,keep,d].astype(int)
            count=np.bincount(v,minlength=5)
            below=np.cumsum(count)-count
            pct[keep,d]+=(below[v]+.5*(count[v]-1))/(len(v)-1)
    return [np.divide(z,n,out=np.full(z.shape,np.nan),where=n>0) for z in [sums/4,pct]]

def check():
    s,orig,records=load()
    assert not (orig=="pending").any()
    assert len(records)>=14400 and int((orig=="prior_round1").sum())==600
    with np.load(OUT/"panel.npz") as f:
        np.testing.assert_array_equal(f["scores"],s)
        np.testing.assert_array_equal(f["origin"],orig)
        assert f["ids"].tolist()==ids and f["axes"].tolist()==axes
    audit=read(OUT/"audit.json")
    assert sha(OUT/"calls.jsonl")==audit["ledger"] and sha(OUT/"panel.npz")==audit["panel"]
    assert audit["valid_new"]+audit["filtered"]==14400
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
        assert len(rows)==15000
        for i,r in enumerate(rows):assert (r["id"],r["judge"],r["source"])==(ids[i//3],names[i%3],orig[i%3,i//3])
        scores=np.array([[float(r[k]) if r[k]!="?" else np.nan for k in axes] for r in rows])
        np.testing.assert_array_equal(scores.reshape(5000,3,10).transpose(1,0,2),s)
    with (OUT/"embeddings.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
        assert len(rows)==10000
        for i,r in enumerate(rows):assert (r["id"],r["method"])==(ids[i//2],("raw","rank")[i%2])
        embeddings=np.array([[float(r[k]) if r[k]!="?" else np.nan for k in axes] for r in rows])
    pred_path=OUT/"evaluation"
    report=read(pred_path/"loss.json")
    assert report["sizes"]==cfg["sizes"] and report["train_votes"]==31456
    for n in cfg["sizes"]:
        p=OUT/f"targets_{n}.npz"
        assert sha(p)==report["points"][str(n)]["target_sha256"]
        with np.load(p,allow_pickle=False) as t:
            assert t["ids"].tolist()==ids[:n]
            raw,rank=independent(s[:,:n])
            for j,(label,expected) in enumerate(zip(["raw","rank"],[raw,rank])):
                np.testing.assert_allclose(t[label],expected,rtol=0,atol=1e-12,equal_nan=True)
                if n==5000:np.testing.assert_allclose(embeddings[j::2],expected,rtol=0,atol=1e-12,equal_nan=True)
    data,lookup=inputs()
    assert set(ids)==set(lookup)
    mask=data[7]<0
    dev=data[0][mask]
    y=data[3][mask]
    with np.load(pred_path/"loss_predictions.npz") as f, np.load(OLD/"evaluation_m3_r5"/"loss_predictions.npz") as old:
        np.testing.assert_array_equal(f["dev_id"],dev.astype("S64"))
        np.testing.assert_array_equal(f["dev_id"],old["dev_id"])
        np.testing.assert_allclose(f["raw_200"],old["r1_mean"],rtol=0,atol=1.e-7)
        losses={k:np.logaddexp(0.,-(2*y-1)*f[k]) for k in report["loss"]}
    for k,v in losses.items():np.testing.assert_allclose(v.mean(),report["loss"][k],atol=1.e-12,rtol=0)
    diffs={key:losses[key.split(" minus ")[0]]-losses[key.split(" minus ")[1]] for key in report["deltas"]}
    for k,z in diffs.items():np.testing.assert_allclose(z.mean(),report["deltas"][k]["delta"],atol=1.e-12,rtol=0)
    ci=e.fit.paired_intervals(dev,np.column_stack(list(diffs.values()))).T
    np.testing.assert_allclose(ci,[report["deltas"][k]["ci"] for k in diffs],atol=1.e-12,rtol=0)
    with (OUT/"curve.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["n","raw_mean","rank_based","rank_minus_raw","low95","high95","baseline","raw_minus_baseline","rank_minus_baseline","missing_coordinates","primary"])
        base=report["loss"]["shared"]
        for n in cfg["sizes"]:
            x,z=[report["loss"][k+"_"+str(n)] for k in ("raw","rank")]
            rec=report["deltas"][f"rank_{n} minus raw_{n}"]
            w.writerow([n,x,z,rec["delta"],*rec["ci"],base,x-base,z-base,sum(report["points"][str(n)]["unknown"]["raw"]),int(n==5000)])
    print("Verified 15,000 cells, 8 prefixes, all targets and prediction hashes, the 200-prompt bridge, and",len(diffs),"paired contrasts")
if __name__=="__main__":
    with threadpool_limits(limits=1):check()
