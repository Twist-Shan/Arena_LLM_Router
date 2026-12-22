"""Strict prompt-grouped OOF projections for Raw Mean. No preference labels enter the kernel."""
import json, sys, time
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from panel_all import evaluate as panel
from panel_all import exact_kernel as kr
e=panel.e
SRC=panel.DEFAULT
OUT=ROOT/"local"/"discrimination"
OUT.mkdir(exist_ok=True,parents=True)
PLAN=e.read(HERE/"plan.json")

def source():
    data,lookup,_,stamp=panel.inputs(SRC)
    ids,folds=data[0],data[7]
    tr=folds>=0
    assert tr.sum()==31456 and (~tr).sum()==3808
    labels,keys,y,sha=panel.base.read_targets(SRC/"targets_29951.npz",29951,lookup)
    doc=e.read(SRC/"evaluation"/"loss.json")
    entry=doc["points"]["29951"]
    assert doc["fit_sha256"]==stamp and entry["target_sha256"]==sha
    assert len(set(keys))==29951 and set(keys)==set(ids[tr]) and not set(keys)&set(ids[~tr])
    index={k:i for i,k in enumerate(ids) if tr[i]}
    pos=np.array([index[k] for k in keys])
    assert len(set(zip(ids[tr],folds[tr])))==len(pos)
    return data,y[:,:10],pos,stamp+sha

def path(k):return OUT/f"features_{k}.npz"

def transform(data,target,pos,stamp,k,threads=8):
    ids,x,folds=data[0],data[5],data[7]
    use=(folds>=0)&(folds!=k)
    valid=folds==k
    take=pos[use[pos]]
    labels=target[use[pos]]
    anchor=x[take]
    assert not set(ids[use])&set(ids[valid]) and set(ids[use])==set(ids[take])
    fname=path(k)
    if fname.exists():
        with np.load(fname) as f:
            assert str(f["stamp"])==stamp and np.array_equal(f["take"],take)
            assert np.array_equal(f["index"],np.flatnonzero(use|valid))
            assert np.isfinite(f["values"]).all()
        print(f"Fold {k} reused",flush=True)
        return
    start=time.monotonic()
    with threadpool_limits(threads,user_api="blas"):
        if k>=0:
            alpha,loo,diag=kr.coefficients(anchor,labels,OUT)
        else:
            folder=SRC/"evaluation"
            entry=e.read(folder/"loss.json")["points"]["29951"]
            cache=folder/entry["kernel_file"]
            assert e.sha(cache)==entry["kernel_sha256"]
            with np.load(cache) as f:
                alpha=f["alpha"][:,:10]
                loo=f["loo"][:,:10]
            diag=kr.residuals(anchor,labels,alpha,loo)
        which={ids[t]:j for j,t in enumerate(take)}
        v=np.zeros((len(ids),10))
        v[use]=loo[[which[u] for u in ids[use]]]
        v[valid]=kr.predict(x[valid],anchor,alpha)
        ix=np.flatnonzero(use|valid)
        assert np.isfinite(v[ix]).all()
        e.save_npz(fname,stamp=stamp,take=take,index=ix,values=v[ix].clip(0,1),alpha=alpha,
                   diagnostics=json.dumps(diag))
    print(f"Fold {k}: {len(take)} train prompts, {valid.sum()} votes held out, {time.monotonic()-start:.1f}s",flush=True)

if __name__=="__main__":
    with threadpool_limits(1):
        src=source()
        for k in [0,1,2,3,4,-1]:transform(*src,k)
