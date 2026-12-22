"""Cross-fit matched conditional Bradley-Terry models with and without legacy gap terms."""
import time, sys, argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
from scipy.optimize import minimize
from features import source,path,e,SRC,OUT,HERE,PLAN
from common import normalized
from nonlinear import gate_features

fit=e.fit

def masks(folds,k):
    return (folds>=0)&(folds!=k),folds==k

def build(data,need,k):
    ids,a,b,y,tags,x,shape,folds=data[:8]
    tr,val=masks(folds,k)
    assert not set(ids[tr])&set(ids[val])
    assert set(np.r_[a[tr],b[tr]])==set(range(52))
    blocks={}
    params={}
    for name,z in zip(("tags","text","shape"),(tags,x,shape)):
        mu=z[tr].mean(0)
        scale=(np.sqrt(z[tr].var(0).sum()/10) if name=="text" else
               np.maximum(z[tr].std(0),1e-6)*np.sqrt(z.shape[1]/10))
        blocks[name]=(z-mu)/scale
        params[name+"_mean"]=mu
        params[name+"_scale"]=scale
    h,d,_=fit.design((),{},a,b,tr)
    s=fit.ridge(h,d,np.ones(len(d)),y[tr],np.zeros(len(d)))
    gap=s[a]-s[b]
    lin,poly,extra=gate_features(blocks,tr,gap)
    params.update(extra,strength=s)
    blocks["need"],params["need_mean"],params["need_scale"],keep=normalized(need,tr)
    assert keep.all()
    j=np.column_stack((lin[tr],poly[tr],blocks["text"][tr]*gap[tr,None]))
    jv=np.column_stack((lin[val],poly[val],blocks["text"][val]*gap[val,None]))
    del lin,poly
    mat,diag,d=fit.design(tuple(blocks),blocks,a,b,tr)
    valmat,_,_=fit.design(tuple(blocks),blocks,a,b,val)
    portion=np.r_[1.,np.full(tags.shape[1]+x.shape[1],300.),np.full(shape.shape[1],500.),np.full(10,500.)]
    reg=np.tile(portion,len(s))
    shared_reg=np.r_[np.full(22,250.),np.full(253,1500.),np.full(384,300.)]
    assert d==len(portion) and j.shape[1]==len(shared_reg)
    g=len(reg)
    init=np.zeros(g)
    init[::d]=s
    observed=y[tr]
    # No modulation of the global strength gap. Keep every model-specific feature.
    plain=fit.ridge(mat,diag,reg,observed,init)
    params.update(plain_coef=plain.reshape(len(s),d),plain=valmat@plain)
    penalty=np.r_[reg,shared_reg]
    scale=(penalty+np.r_[diag,.25*(j*j).sum(0)])**(-.5)
    def fg(c):
        w=c*scale
        v=mat@w[:g]+j@w[g:]
        err=expit(v)-observed
        cost=fit.nll(observed,v).sum()+.5*w@(penalty*w)
        grad=np.r_[mat.T@err,j.T@err]+penalty*w
        return cost,grad*scale
    res=minimize(fg,np.r_[init,np.zeros(len(shared_reg))]/scale,method="L-BFGS-B",jac=True,
                 options=dict(maxiter=350,ftol=1.e-11,gtol=1.e-7))
    if not res.success:raise RuntimeError(res.message)
    weight=res.x*scale
    params.update(current_coef=weight[:g].reshape(len(s),d),gate=weight[g:],
                  current=valmat@weight[:g]+jv@weight[g:],ix=np.flatnonzero(val),need=need[val])
    if k==-1:
        p=SRC/"evaluation"
        with np.load(p/"loss_predictions.npz") as saved:
            np.testing.assert_array_equal(saved["dev_id"],ids[val].astype("S64"))
            diff=np.max(abs(saved["raw_29951"]-params["current"]))
            print("Current reference max logit error",diff,flush=True)
            assert diff<2e-6
            params["current"]=saved["raw_29951"]
    return params

def verify(data,k,p):
    ids,a,b,_,tags,x,shape,folds=data[:8]
    tr,val=masks(folds,k)
    np.testing.assert_array_equal(p["ix"],np.flatnonzero(val))
    std=[(z[val]-p[n+"_mean"])/p[n+"_scale"] for n,z in zip(("tags","text","shape"),(tags,x,shape))]
    z=np.column_stack([np.ones(val.sum()),*std,(p["need"]-p["need_mean"])/p["need_scale"]])
    core=np.clip(np.c_[std[0],std[2]],-3.,3.)
    i,j=np.triu_indices(core.shape[1])
    phi=np.column_stack([(core-p["linear_mean"])/p["linear_scale"],
                         (core[:,i]*core[:,j]-p["poly_mean"])/p["poly_scale"],std[1]])
    for name in ("plain","current"):
        scores=z@p[name+"_coef"].T
        if name=="current":scores+=np.outer(phi@p["gate"],p["strength"])
        q=np.arange(val.sum())
        pred=scores[q,a[val]]-scores[q,b[val]]
        np.testing.assert_allclose(pred,p[name],rtol=0,atol=2e-6 if k==-1 else 1e-10)

def file(k):return OUT/f"base_{k}.npz"
def main(wait):
    data,_,_,stamp=source()
    for k in [0,1,2,3,4,-1]:
        start=time.monotonic()
        while wait and not path(k).exists() and time.monotonic()-start<600:time.sleep(4)
        with np.load(path(k)) as f:
            assert str(f["stamp"])==stamp
            need=np.zeros((len(data[0]),10))
            need[f["index"]]=f["values"]
        dest=file(k)
        sig=e.sha(path(k))+e.sha(HERE/"base.py")
        if not dest.exists():
            tick=time.monotonic()
            params=build(data,need,k)
            verify(data,k,params)
            e.save_npz(dest,signature=sig,**params)
            print("Fitted both models, fold",k,round(time.monotonic()-tick,1),"s",flush=True)
        with np.load(dest) as f:
            assert str(f["signature"])==sig
            verify(data,k,f)
            np.testing.assert_array_equal(f["need"],need[f["ix"]])
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--wait",action="store_true")
    with threadpool_limits(1):main(ap.parse_args().wait)
