"""Read-only verification of panel, agreement, primary and sensitivity results."""
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from rate import OUT,ROOT,AXES,digest,load
from assemble import read
from losses import replay,arguments,panels,fit

def main():
    data,_,rows,reps=arguments()
    audit=read(OUT/"ratings.json")
    report=read(OUT/"loss.json")
    check=read(OUT/"all200"/"loss.json")
    robust=read(OUT/"sensitivity.json")
    a=read(OUT/"agreement.json")
    d=read(OUT/"diagnostics.json")
    assert audit["panel"]==report["panel_sha256"]==check["panel_sha256"]==a["input_sha256"]==digest(OUT/"panel.npz")
    assert audit["plan"]==digest(ROOT/"panel200"/"plan.json") and audit["manifest"]==digest(OUT/"manifest.json")
    orders=read(OUT/"orders.json")
    assert digest(OUT/"orders.json")==read(OUT/"manifest.json")["key_hash"]
    with np.load(OUT/"panel.npz") as f:
        s=f["scores"]
        ids=f["ids"].tolist()
        keys,_,meta=panels(f,rows,reps["N"])
    assert ids==orders["ids"] and len(keys)==meta["complete"]==report["complete"]
    for i,tag in enumerate(audit["jobs"]):
        assert digest(OUT/(tag+".tsv"))==audit["jobs"][tag]
        load(tag)
        for j,row in enumerate((OUT/(tag+".tsv")).read_text().splitlines()):
            idx=ids.index(orders["orders"][tag][j])
            np.testing.assert_equal(s[i//3,i%3,idx],np.array([np.nan if x=="?" else int(x) for x in row.split()[1]]))
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f)))==1800
    with (OUT/"review.html").open(encoding="utf8") as f:
        assert f.read().count("<article id=")==d["review"]["count"]
    # Recompute each first-pass kappa from its 5x5 contingency table.
    for pair in a["between_first"]["pairs"]:
        i,j=[a["models"].index(pair[k]) for k in ("left","right")]
        for t,k in enumerate(AXES):
            x,y=s[i,0,:,t],s[j,0,:,t]
            use=np.isfinite(x+y)
            n=np.histogram2d(x[use],y[use],bins=(np.arange(6)-.5,np.arange(6)-.5))[0]
            expected=np.outer(n.sum(1),n.sum(0))/n.sum()
            q=(np.arange(5)-np.arange(5)[:,None])**2
            value=1-(q*n).sum()/(q*expected).sum()
            np.testing.assert_allclose(value,pair["by_axis"][k]["qwk"],atol=1e-12,rtol=0)
    with np.load(OUT/"loss_weights.npz") as w,np.load(OUT/"loss_predictions.npz") as p:
        replay(data,keys,w,p,report)
    mask=data[7]<0
    with np.load(OUT/"sensitivity_weights.npz") as w,np.load(OUT/"sensitivity_predictions.npz") as p:
        logits=dict(dev_id=data[0][mask].astype("S64"),**dict(p))
        local=dict(loss={name:robust["loss"][name] for name in p.files},loss_averages={},deltas={})
        replay(data,keys,w,logits,local)
    for k,delta in robust["deltas"].items():
        x,y=k.split(" minus ")
        np.testing.assert_allclose(robust["loss"][x]-robust["loss"][y],delta["delta"],atol=1e-12,rtol=0)
    for p in (OUT/"all200").glob("*.npz"):
        with np.load(p) as f:
            assert f["order"].tolist()==ids
            np.testing.assert_allclose(fit.nll(data[3][mask],f["pred"]).mean(),check["loss"][p.stem],atol=1e-10,rtol=0)
    print("Verified all ratings, first-round kappa, stored predictions, primary and robustness fits.")

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
