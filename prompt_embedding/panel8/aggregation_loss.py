"""Compare four fixed aggregation rules, with and without clipping, on identical Arena votes."""
import argparse
from itertools import combinations
import numpy as np
from threadpoolctl import threadpool_limits
from judge_aggregation import OUT, SRC, PLAN, METHODS, HERE, targets, export, digest
from evaluate import (arguments,fit,read,train,signature,intervals,replay,write_tables,dump,save_npz,
                      BOOT_SEED,RIDGE,REF)

def evaluate(data,preds,meta):
    dev=data[7]<0
    ids,y=data[0][dev],data[3][dev]
    loss={k:fit.nll(y,v) for k,v in preds.items()}
    pairs=[]
    for prefix in ("","free_"):
        group=[prefix+k for k in METHODS]
        pairs.extend((b,a) for a,b in combinations(group,2))
        pairs.extend((k,"shared") for k in group)
    pairs.extend(("free_"+k,k) for k in METHODS)
    vals=[loss[a]-loss[b] for a,b in pairs]
    _,ix=np.unique(ids,return_inverse=True)
    n=np.bincount(ix)
    assert len(n)==3610 and len(y)==3808 and int((~dev).sum())==31456
    assert fit.BOOT==PLAN["draws"] and BOOT_SEED==PLAN["seed"]
    ci=intervals(ix,n,[*loss.values(),*vals])
    diffs={a+" minus "+b:dict(delta=float(vals[i].mean()),ci=ci[len(loss)+i].tolist())
           for i,(a,b) in enumerate(pairs)}
    return dict(**meta,loss={k:float(v.mean()) for k,v in loss.items()},loss_ci95=dict(zip(loss,ci[:len(loss)].tolist())),
                prompt_equal={k:float((np.bincount(ix,weights=v)/n).mean()) for k,v in loss.items()},
                loss_averages={},deltas=diffs,primary="calibrated minus raw",train_votes=31456,dev_votes=len(y),
                dev_prompts=len(n),bootstrap_seed=BOOT_SEED,bootstrap_draws=fit.BOOT,ridge=RIDGE,
                interval_unit="paired percentile interval, grouped development prompts, fixed predictions")

def run(verify=False):
    labels,axes,native,z,params=targets()
    if not verify:export(labels,axes,native,z,params)
    with np.load(OUT/"targets.npz") as f:
        assert labels==f["ids"].tolist() and axes==f["axes"].tolist()
        for k,v in z.items():np.testing.assert_array_equal(f[k],v)
    data,_,rows,_=arguments()
    lookup={r["id"]:r["key"] for r in rows[:5000] if r["part"]=="train"}
    keys=[lookup[label] for label in labels]
    ids,tr=data[0],data[7]>=0
    assert len(set(keys))==200 and set(keys)<=set(ids[tr]) and set(keys).isdisjoint(ids[~tr])
    stamp=signature(data,keys)
    orig=SRC/"evaluation"
    prev=read(orig/"loss.json")
    assert PLAN["panel"]==prev["panel_sha256"] and digest(REF)==prev["reference_sha256"] and stamp==prev["fit_sha256"]
    meta=dict(panel=PLAN["panel"],fit_sha256=stamp,plan_sha256=digest(HERE/"aggregation_plan.json"),
              model_sha256=digest(HERE/"judge_aggregation.py"),targets_sha256=digest(OUT/"targets.npz"))
    if not verify:
        pred,weights=train(data,keys,z,OUT/"fit_cache",stamp,workers=2)
        report=evaluate(data,pred,meta)
        write_tables(OUT,report)
        save_npz(OUT/"weights.npz",**weights)
        save_npz(OUT/"predictions.npz",dev_id=ids[~tr].astype("S64"),**pred)
        dump(OUT/"loss.json",report)
    report=read(OUT/"loss.json")
    with np.load(OUT/"weights.npz") as weights,np.load(OUT/"predictions.npz") as pred,np.load(orig/"loss_predictions.npz") as old:
        replay(data,keys,weights,pred,report)
        np.testing.assert_array_equal(pred["dev_id"],old["dev_id"])
        for k,prevkey in [("shared","shared"),("raw","all_mean")]:
            np.testing.assert_allclose(pred[k],old[prevkey],rtol=0,atol=1.e-7)
            np.testing.assert_allclose(report["loss"][k],prev["loss"][prevkey],rtol=0,atol=1.e-10)
        assert evaluate(data,{k:pred[k] for k in ("shared",*z)},meta)==report
        print("Verified dev logits and bootstrap from weights")
        for k,v in report["loss"].items():
            print(k, "%.10f"%v, report["deltas"].get(k+" minus "+("free_raw" if k.startswith("free_") else "raw"),""))
        print("Calibrated vs shared",report["deltas"]["calibrated minus shared"])
        print("Unclipped vs original",report["deltas"]["free_raw minus raw"])
        assert all(weights[k+"_keep"].all() for k in z)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--verify",action="store_true")
    with threadpool_limits(limits=1):run(**vars(ap.parse_args()))
