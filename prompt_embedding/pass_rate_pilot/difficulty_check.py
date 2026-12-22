"""Does a pre-existing difficulty scale add to the full Raw Mean predictor? Offline."""
from pathlib import Path
import sys, json, types
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panel_all import evaluate as panel
from common import arguments, normalized
import losses

SRC=ROOT/"local"/"panel_all"/"evaluation"
OUT=ROOT/"local"/"pass_rate_pilot"

def features():
    data,_,rows,reps=arguments()
    ids,x=data[0],data[5]
    tr=data[7]>=0
    assert tr.sum()==31456 and (~tr).sum()==3808 and len(set(ids[~tr]))==3610
    report=panel.e.read(SRC/"loss.json")
    point=report["points"]["29951"]
    assert panel.e.sha(SRC/point["file"])==point["sha256"]
    assert panel.e.sha(SRC/point["kernel_file"])==point["kernel_sha256"]
    with np.load(SRC/point["file"]) as f,np.load(SRC/point["kernel_file"]) as k:
        keys=list(f["anchor_id"].astype(str))
        assert len(keys)==len(set(keys))==29951 and set(keys)==set(ids[tr]) and not set(keys)&set(ids[~tr])
        np.testing.assert_array_equal(f["dev_id"],ids[~tr].astype("S64"))
        np.testing.assert_array_equal(f["ids"],k["ids"])
        mapping={v:j for j,v in enumerate(keys)}
        positions=np.array([mapping.get(v,-1) for v in ids])
        with threadpool_limits(6,user_api="blas"):
            n=panel.proxies(data,f["anchor"],positions,k["alpha"][:,:10],k["loo"][:,:10])
        ref=f["raw_29951"]
        np.testing.assert_allclose(normalized(n,tr)[1],f["raw_29951_mu"],rtol=0,atol=1e-10)
    # Old one-judge 0-4 difficulty. No dev annotations enter either model.
    d=reps["N_D"][:5000,10:]
    valid=np.isfinite(d).all(1)
    assert valid.sum()==4979
    targets={r["key"]:np.r_[d[i],(d[i]>0).astype(float)] for i,r in enumerate(rows[:5000]) if valid[i]}
    assert set(targets)<=set(keys) and len(targets)==4979
    with threadpool_limits(6,user_api="blas"):
        extra,_=losses.predict(ids,x,tr,targets)
    print("Training difficulty targets",len(targets),flush=True)
    return data,tr,n,extra[:,:10],extra[:,10:],ref

def two_blocks(raw,tr):
    # Sensitivity: keep coefficient scaling of each block identical to a ten-feature fit.
    z,mu,scale,keep=normalized(raw,tr)
    assert keep.all() and len(keep)==20
    return z*np.sqrt(2),mu,scale/np.sqrt(2),keep

def solve_design(data,tr,width,normalize):
    f=losses.shared_design
    # Use the legacy model unchanged except for the extra block width and its scaling.
    fun=types.FunctionType(f.__code__,dict(f.__globals__,WIDTH=width,normalized=normalize))
    return fun(data,tr)[1]

def run():
    data,tr,n,d,active,ref=features()
    y=data[3][~tr]
    ids=data[0][~tr]
    p={"N":ref}
    weights={}
    for width,fn,cases in [(10,normalized,{"N":n}),
          (20,normalized,{"ND":np.c_[n,d],"NA":np.c_[n,active]}),
          (20,two_blocks,{"ND_fixed":np.c_[n,d],"NA_fixed":np.c_[n,active]})]:
        fit=solve_design(data,tr,width,fn)
        for code,raw in cases.items():
            v,params=fit(raw)
            if code=="N":
                np.testing.assert_allclose(v,ref,atol=1.e-7,rtol=0)
            else:
                p[code]=v
            weights.update({code+"_"+k:u for k,u in params.items()})
            print(code,np.logaddexp(0.,(1-2*y)*v).mean(),flush=True)
        del fit
    ls={k:np.logaddexp(0.,(1-2*y)*v) for k,v in p.items()}
    pairs=[("ND","N"),("ND","NA"),("NA","N"),("ND_fixed","N"),("ND_fixed","NA_fixed"),("NA_fixed","N")]
    diffs=np.column_stack([ls[a]-ls[b] for a,b in pairs])
    bounds=panel.e.fit.paired_intervals(ids,diffs).T
    _,ix=np.unique(ids,return_inverse=True)
    np.testing.assert_allclose(bounds,panel.e.intervals(ix,np.bincount(ix),diffs.T),rtol=0,atol=1e-12)
    results=dict(dev_votes=len(y),dev_prompts=len(set(ids)),training_votes=int(tr.sum()),
                 need_train_prompts=29951,difficulty_train_prompts=4979,primary="ND minus N",
                 loss={k:float(v.mean()) for k,v in ls.items()},
                 changes={a+" minus "+b:dict(delta=float(diffs[:,i].mean()),ci=bounds[i].tolist()) for i,(a,b) in enumerate(pairs)})
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/"difficulty_check.npz",dev_ids=ids.astype("S64"),**p,**weights)
    with np.load(OUT/"difficulty_check.npz") as saved:
        for code in p:np.testing.assert_array_equal(saved[code],p[code])
    (OUT/"difficulty_check.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(json.dumps(results))
if __name__=="__main__":
    with threadpool_limits(1):run()
