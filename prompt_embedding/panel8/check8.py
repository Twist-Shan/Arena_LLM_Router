"""Independent round-trip checks of the CSVs, fitted contrasts and scoring audit."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/"local"/"panel8"
def read(name):
    return json.loads((D/name).read_text(encoding="utf8"))
def rows(name):
    with (D/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def values(d):
    return [float(d[k]) if d[k]!="?" else np.nan for k in "KRMIFEGCVQ"]
def avg(x,axis):
    return np.ma.masked_invalid(x).mean(axis).filled(np.nan)
def main():
    with np.load(D/"panel.npz") as file:
        x=file["scores"]
        mask=file["returned"]
        ids=file["ids"].tolist()
        names=file["models"].tolist()
    labels=[v["short"] for v in json.loads((Path(__file__).parent/"plan.json").read_text())["models"]]
    raw=rows("scores.csv")
    counters=Counter((p["id"],p["judge"],p["round"]) for p in raw)
    assert len(raw)==len(counters)==8000 and x.shape==(8,5,200,10)
    arr=np.empty_like(x)
    for d in raw:
        idx=labels.index(d["judge"]),int(d["round"])-1,ids.index(d["id"])
        arr[idx]=values(d)
        assert (d["status"]=="returned")==mask[idx]
    np.testing.assert_equal(x,arr)
    within=avg(x,1)
    overall=avg(within,0)
    assert not np.isnan(overall).any()
    for row in rows("means.csv")+rows("embedding.csv"):
        model=row.get("judge","all")
        actual=(within[labels.index(model)] if model!="all" else overall)[ids.index(row["id"])]
        np.testing.assert_allclose(values(row),actual,atol=1e-10,rtol=0,equal_nan=True)
    assert len(rows("means.csv"))==1800 and len(rows("embedding.csv"))==200
    report=read("audit.json")
    assert report["valid"]==report["unique_receipts"]==mask.sum()
    assert report["marked_unknown"]==np.isnan(x[mask]).sum()
    assert report["filtered"]==sum(d["status"]=="content_filter" for d in raw)
    loss=read("evaluation/loss.json")
    a=read("agreement.json")
    assert report["panel"]==a["new"]["input_sha256"]==loss["panel_sha256"]==sha256((D/"panel.npz").read_bytes()).hexdigest()
    assert a["new"]["models"]==names==list(loss["models"].values())
    assert loss["dev_votes"]==3808 and loss["dev_prompts"]==3610
    for name,vals in loss["deltas"].items():
        p,q=name.split(" minus ")
        np.testing.assert_allclose(loss["loss"][p]-loss["loss"][q],vals["delta"],atol=1e-12)
    print("Verified CSV scores and two-stage means, receipts, panel hashes, and",len(loss["deltas"]),"contrasts.")
    print("Per-axis known judges at all rounds",Counter(np.isfinite(x).all(1).sum(0).ravel().tolist()))
if __name__=="__main__":main()
