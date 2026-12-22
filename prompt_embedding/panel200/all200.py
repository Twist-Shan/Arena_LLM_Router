"""Sensitivity analysis with all 200 IDs. Exclude unknown coordinates only in the KRR for that coordinate.
Run while blinded sheets arrive or after assembly. Independent outputs in local/panel200/all200/.
"""
from pathlib import Path
from collections import defaultdict
import time,sys,json
import numpy as np
from threadpoolctl import threadpool_limits
from rate import OUT, AXES, digest
from agreement import mean
from losses import shared_design, predict, statistics, reference, arguments, replay, REF, dump, panels

def sheets(tag,order,ix):
    f=OUT/(tag+".tsv")
    if not f.exists(): return None
    lines=f.read_text(encoding="utf8").splitlines()
    if len(lines)!=200: return None
    z=np.zeros((200,10))
    for j,line in enumerate(lines):
        no,code=line.split("\t")
        assert int(no)==j+1 and len(code)==10
        z[ix[order[j]]]=[float(n) if n!="?" else np.nan for n in code]
    return z/4.

def estimate(data,keys,raw,anchor_ids):
    ids,x,train=data[0],data[5],data[7]>=0
    groups=defaultdict(list)
    for j in range(10): groups[tuple(np.flatnonzero(np.isfinite(raw[:,j])))].append(j)
    full=np.zeros((len(ids),10))
    alpha=np.zeros((201,10))
    for group,columns in groups.items():
        assert len(group)>1
        Z,P=predict(ids,x,train,{keys[i]:raw[i,columns] for i in group})
        rank={k:i for i,k in enumerate(anchor_ids)}
        pos=[rank[k] for k in P["anchor_id"]]+[200]
        full[:,columns]=Z
        alpha[np.ix_(pos,columns)]=P["alpha"]
    return full,alpha

def run():
    out=OUT/"all200"
    out.mkdir(exist_ok=True)
    data,_,rows,reps=arguments()
    ids,x,tr=data[0],data[5],data[7]>=0
    orders=json.loads((OUT/"orders.json").read_text())
    labels=orders["ids"]
    ix={k:i for i,k in enumerate(labels)}
    lookup={row["id"]:i for i,row in enumerate(rows[:5000])}
    indices=[lookup[k] for k in labels]
    keys=[rows[i]["key"] for i in indices]
    src={pid:i for i,pid in enumerate(ids) if tr[i] and pid in set(keys)}
    assert len(src)==200
    W,fit=shared_design(data,tr)
    W.update(anchor_id=np.array(list(src),dtype="S64"),anchor=x[list(src.values())])
    preds={"shared":reference(data,~tr)}
    targets={"old":reps["N"][indices]}
    missing={}
    started=time.monotonic()
    while True:
        for i,a in enumerate("abc",1):
            for j in (1,2,3):
                k=f"m{i}_r{j}"
                if k not in targets:
                    t=a+str(j)
                    z=sheets(t,orders['orders'][t],ix)
                    if z is not None:targets[k]=z
        for i in (1,2,3):
            for key,parts in [(f"m{i}_mean",[f"m{i}_r{j}" for j in (1,2,3)]),
                              (f"r{i}_mean",[f"m{j}_r{i}" for j in (1,2,3)])]:
                if key not in targets and all(k in targets for k in parts):
                    targets[key]=mean(np.stack([targets[k] for k in parts]),0)
        if len(targets)==16:
            targets["all_mean"]=mean(np.stack([targets[f"m{i}_r{j}"] for i in (1,2,3) for j in (1,2,3)]),0)
        todo=[k for k in targets if k not in preds]
        if todo:
            k=todo[0]
            z=targets[k]
            missing[k]=np.isnan(z).sum(0).tolist()
            cache=out/(k+".npz")
            if cache.exists():
                with np.load(cache) as saved:
                    np.testing.assert_allclose(saved["target"],z,rtol=0,atol=0,equal_nan=True)
                    np.testing.assert_array_equal(saved["order"],labels)
                    pred=saved["pred"]
                    state={v:saved[v] for v in ("mu","scale","keep","coef","gate","alpha")}
            else:
                raw,alpha=estimate(data,keys,z,W["anchor_id"])
                pred,state=fit(raw)
                state["alpha"]=alpha
                np.savez(cache,order=labels,target=z,pred=pred,**state)
            W.update({k+"_"+name:val for name,val in state.items()})
            preds[k]=pred
            print("Verified panel input",k,len(preds)-1,flush=True)
            continue
        if len(preds)==18 and (OUT/"panel.npz").exists():break
        if time.monotonic()-started>3600: raise RuntimeError("Waiting for all scores, run again when complete.")
        time.sleep(4)
    with np.load(OUT/"panel.npz") as panel:
        _,_,meta=panels(panel,rows,reps["N"])
        np.testing.assert_array_equal(panel["ids"],labels)
        for i in (1,2,3):
            for j in (1,2,3):
                np.testing.assert_allclose(targets[f"m{i}_r{j}"],panel["scores"][i-1,j-1]/4,rtol=0,atol=0,equal_nan=True)
    meta.update(excluded=[],n_prompts=200,coordinate_unknown=missing,missing_policy="For each axis average known scores, omit remaining unknowns from that axis only.")
    result=statistics(data,preds,meta)
    result.update(panel_sha256=digest(OUT/"panel.npz"),reference_sha256=digest(REF))
    preds["dev_id"]=ids[~tr].astype("S64")
    replay(data,keys,W,preds,result)
    dump(out/"loss.json",result)
    print(result["primary"],result["deltas"][result["primary"]],flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
