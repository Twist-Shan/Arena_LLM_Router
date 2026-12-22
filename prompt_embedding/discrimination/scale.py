"""Fit positive prompt multipliers on out-of-fold human preference predictions only."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from features import e,OUT,PLAN,HERE,source,path
from base import file,verify

def get(data,k):
    with np.load(file(k)) as f:
        assert str(f["signature"])==e.sha(path(k))+e.sha(HERE/"base.py")
        verify(data,k,f)
        ix=f["ix"]
        assert np.array_equal(ix,np.flatnonzero(data[7]==k))
        return ix,np.column_stack((f["need"],data[6][ix],data[5][ix])),f["current"],f["plain"]

def training(data):
    folds=data[7]
    train=folds>=0
    ix=np.flatnonzero(train)
    byid=np.full(len(train),-1)
    byid[ix]=np.arange(len(ix))
    x=np.full((len(ix),406),np.nan)
    scores={k:np.full(len(ix),np.nan) for k in ("current","plain")}
    for k in range(PLAN["folds"]):
        rows,raw,a,b=get(data,k)
        p=byid[rows]
        assert (p>=0).all() and np.isnan(x[p]).all()
        x[p]=raw
        scores["current"][p]=a
        scores["plain"][p]=b
    assert np.isfinite(x).all() and all(np.isfinite(v).all() for v in scores.values())
    ids=data[0][train]
    unique,first,inverse=np.unique(ids,return_index=True,return_inverse=True)
    assert len(unique)==29951
    np.testing.assert_allclose(x,x[first][inverse],rtol=0,atol=1e-10)
    return x,scores,folds[ix],data[3][ix]

def norm(x):
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-6)
    sd[10:22]*=np.sqrt(12/10)
    sd[22:]=np.sqrt(x[:,22:].var(0).sum()/10.)
    return mu,sd

def objective(w,z,u,y,lam):
    # No free slope on the base logits, other than the calibrated scale.
    p=expit(w[0]+z@w[1:])
    v=(2*p)*u
    error=(expit(v)-y)*u*(2*p*(1-p))
    return (np.logaddexp(0.,(1.-2*y)*v).sum()+.5*lam*np.dot(w[1:],w[1:]),
            np.r_[error.sum(),z.T@error+lam*w[1:]])

def solve(z,u,y,lam):
    assert np.isfinite(z).all() and np.isfinite(u).all()
    h=np.r_[.0625*(u@u),lam+.0625*(np.square(u)@np.square(z))]
    s=1./np.sqrt(h)
    def fg(c):
        cost,grad=objective(c*s,z,u,y,lam)
        return cost,grad*s
    r=minimize(fg,np.zeros(z.shape[1]+1),method="L-BFGS-B",jac=True,
               options={"ftol":1e-13,"gtol":1e-8,"maxiter":300,"maxls":60})
    if not r.success:raise RuntimeError(r.message)
    assert np.linalg.norm(r.jac,np.inf)<1e-3
    return s*r.x

def design(x,family):
    d={"constant":0,"need":10,"all":406}[family]
    return np.ascontiguousarray(x[:,:d])

def rate(w,z):return 2.*expit(w[0]+z@w[1:])

def grad_test():
    rng=np.random.default_rng(1877)
    z=rng.normal(size=(40,7))
    u=rng.normal(size=40)
    y=rng.integers(2,size=40)
    w=rng.normal(size=8)
    _,grad=objective(w,z,u,y,3.)
    step=1e-5
    delta=np.array([(objective(w+v,z,u,y,3.)[0]-objective(w-v,z,u,y,3.)[0])/(2*step)
                    for v in step*np.eye(len(w))])
    np.testing.assert_allclose(grad,delta,atol=1e-8,rtol=0)

def select(x,scores,folds,y):
    # A level-two tuning score on the training set. Only independent dev serves as evaluation.
    opts=[("constant",0)]+[(fam,v) for fam in PLAN["families"] for v in PLAN["lambda"]]
    out={b:np.full((len(opts),len(y)),np.nan) for b in scores}
    for k in range(PLAN["folds"]):
        val=folds==k
        tr=~val
        mu,s=norm(x[tr])
        xt=(x[tr]-mu)/s
        xv=(x[val]-mu)/s
        for i,(fam,lam) in enumerate(opts):
            z=design(xt,fam)
            zv=design(xv,fam)
            for name,u in scores.items():
                w=solve(z,u[tr],y[tr],lam)
                out[name][i,val]=rate(w,zv)*u[val]
    report={}
    for b,pred in out.items():
        assert np.isfinite(pred).all()
        risk=e.fit.nll(y,pred).mean(1)
        table=[dict(features=fam,ridge=lam,training_cv_loss=float(v)) for (fam,lam),v in zip(opts,risk)]
        best=int(1+np.argmin(risk[1:]))
        report[b]={"base_oof_loss":float(e.fit.nll(y,scores[b]).mean()),"candidates":table,"selected":table[best]}
    return report

def lock(data):
    grad_test()
    x,scores,folds,y=training(data)
    choice=select(x,scores,folds,y)
    mu,sd=norm(x)
    z=(x-mu)/sd
    saved=dict(mean=mu,sd=sd,folds=folds)
    for b,u in scores.items():
        saved[b+"_oof"]=u
        r=choice[b]["selected"]
        saved[b+"_w"]=solve(design(z,r["features"]),u,y,r["ridge"])
        saved[b+"_global"]=solve(design(z,"constant"),u,y,0)
    meta=dict(plan=PLAN,training_choices=choice,bases=[e.sha(file(k)) for k in range(5)])
    dest=OUT/"choice.json"
    if dest.exists():
        assert e.read(dest)==meta
    else:
        dest.write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
    e.save_npz(OUT/"calibration.npz",**saved)
    for k,item in choice.items():print(k,item["selected"],flush=True)

if __name__=="__main__":
    with threadpool_limits(1):lock(source()[0])
