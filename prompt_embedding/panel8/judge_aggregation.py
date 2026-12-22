"""Offline aggregation of the frozen 8 x 5 x 200 x 10 rating panel, no Arena outcomes."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"local"/"panel8"
OUT=SRC/"aggregation"
PLAN=json.loads((HERE/"aggregation_plan.json").read_text(encoding="utf8"))
METHODS=tuple(PLAN["methods"])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def standardize(scores):
    mu=np.nanmean(scores,axis=1,keepdims=True)
    sd=np.nanstd(scores,axis=1,keepdims=True)
    if not np.all(sd>1e-10):
        raise ValueError("A judge-axis is constant or unscored")
    return (scores-mu)/sd

def percentiles(scores):
    # Means with identical rational values are tied, including different repeat counts.
    rounded=np.round(scores,12)
    n=np.isfinite(rounded).sum(1,keepdims=True)
    if np.any(n<2):
        raise ValueError("Each judge-axis needs at least two labeled prompts")
    ranks=rankdata(rounded,axis=1,method="average",nan_policy="omit")
    return (ranks-1)/(n-1)

def unit(y):
    sd=y.std()
    if sd<1e-10:raise ValueError("Constant embedding dimension")
    return (y-y.mean())/sd

def factor(y):
    """One observed-data least-squares factor. y[judge,prompt] in score units 0..4."""
    obs=np.isfinite(y)
    if not obs.any(0).all() or obs.sum(1).min()<2:
        raise ValueError("Insufficient observations")
    n=obs.sum(1)
    means=np.nansum(y,axis=1)/n
    centered=np.where(obs,y-means[:,None],0.)
    z=unit(np.nanmean(y,axis=0))
    def regress(z):
        ex=(obs@z)/n
        dx=np.where(obs,z[None,:]-ex[:,None],0.)
        b=(centered*dx).sum(1)/(dx*dx).sum(1)
        if np.any(b<=0) or not np.isfinite(b).all():
            raise ValueError("Expected positive slopes in this panel")
        return means-b*ex,b
    def update(a,b):
        numerator=(np.where(obs,y-a[:,None],0.)*b[:,None]).sum(0)
        return numerator/((b[:,None]**2)*obs).sum(0)
    prev=np.inf
    for step in range(1,1001):
        a,b=regress(z)
        err=np.nansum((y-a[:,None]-b[:,None]*z)**2)
        if err>prev+1.e-8:raise ValueError("Nonmonotonic factor fit")
        prev=err
        nxt=unit(update(a,b))
        if np.max(np.abs(nxt-z))<1.e-11:break
        z=nxt
    else:raise RuntimeError("Factor not converged")
    np.testing.assert_allclose(z,update(a,b),atol=1e-9,rtol=0)
    residual=np.where(obs,y-a[:,None]-b[:,None]*z,0.)
    np.testing.assert_allclose(residual.sum(1),0,atol=1.e-8)
    np.testing.assert_allclose(residual@z,0,atol=1.e-8)
    np.testing.assert_allclose(b@residual,0,atol=1.e-8)
    return z,a,b,step

def targets():
    assert digest(SRC/"panel.npz")==PLAN["panel"]
    with np.load(SRC/"panel.npz",allow_pickle=False) as p:
        x=p["scores"].astype(float)
        ids,models,ax=[p[k].astype(str).tolist() for k in ("ids","models","axes")]
    assert x.shape==(8,5,200,10) and len(set(ids))==200 and "".join(ax)==PLAN["axes"]
    assert np.all(np.isnan(x)|np.isin(x,range(5)))
    n=np.isfinite(x).sum(1)
    y=np.divide(np.nansum(x,axis=1),n,out=np.full(n.shape,np.nan),where=n>0)
    assert np.all(np.isfinite(y).sum(0)>0)
    raw=np.nanmean(y,axis=0)/4.
    z=np.nanmean(standardize(y),axis=0)
    rank=np.nanmean(percentiles(y),axis=0)
    params=[]
    calibrated=np.empty_like(z)
    for d,axis in enumerate(ax):
        calibrated[:,d],a,b,steps=factor(y[:,:,d])
        for j,m in enumerate(models):
            params.append([axis,m,int((n[j,:,d]>0).sum()),float(a[j]),float(b[j]),steps])
    native=dict(raw=raw,zscore=z,rank=rank,calibrated=calibrated)
    assert tuple(native)==METHODS
    scaled={}
    for k,q in native.items():
        assert np.isfinite(q).all() and np.all(np.ptp(q,axis=0)>1e-8)
        scaled[k]=q if k in ("raw","rank") else (q-q.min(0))/np.ptp(q,axis=0)
    for k,q in native.items():
        # The intercept and training-only BT normalization make positive affine changes
        # immaterial unless clipped. The evaluation verifies no bounds are reached.
        diff=q-q.mean(0)
        scaled["free_"+k]=.5+.2*diff/np.max(np.abs(diff),axis=0)
    assert all(v.min()>=0 and v.max()<=1 for v in scaled.values())
    return ids,ax,native,scaled,params

def export(ids,axes,native,scaled,params):
    OUT.mkdir(exist_ok=True)
    with (OUT/"judge_parameters.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["axis","judge","observed_prompts","intercept_0_to_4","slope_per_sd","iterations"])
        w.writerows(params)
    with (OUT/"embeddings.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","method",*axes])
        for i,pid in enumerate(ids):
            for name in native:w.writerow([pid,name,*scaled[name][i]])
    np.savez_compressed(OUT/"targets.npz",ids=ids,axes=axes,**scaled,
                        **{"native_"+k:v for k,v in native.items()})
    print("200 x 10 embeddings per method. Maximum ALS iterations",max(r[-1] for r in params),flush=True)

if __name__=="__main__":
    export(*targets())
