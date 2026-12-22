"""Learn dimension-wise scales on existing out-of-fold preference predictions, offline."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"discrimination"))
import features as f
import scale as prev
import base

OUT=ROOT/"local"/"axis_scale"
OUT.mkdir(parents=True,exist_ok=True)
plan=f.e.read(HERE/"plan.json")
K=10
codes=list(f.e.AXES)
assert "".join(codes)=="KRMIFEGCVQ"

def parts(data,k):
    ids,a,b=data[:3]
    ix,x,u,_=prev.get(data,k)
    with np.load(base.file(k)) as p:
        # Convert the originally standardized need coefficients to raw [0,1] units.
        # This keeps the old centering correction in the intercept. At zero need
        # the dimension therefore contributes zero change for any multiplier.
        coef=p["current_coef"][:,-K:]/p["need_scale"]
        assert np.all(p["need_scale"]>0)
        assert np.logical_and(x[:,:K]>=0,x[:,:K]<=1).all()
        h=x[:,:K]*(coef[a[ix]]-coef[b[ix]])
        assert not set(ids[ix])&set(ids[(data[7]>=0)&(data[7]!=k)])
    return ix,x[:,:K],u,h,coef

def table(data):
    tr=data[7]>=0
    pos=np.full(len(tr),-1)
    pos[tr]=np.arange(tr.sum())
    x=np.full((tr.sum(),K),np.nan)
    h=np.full_like(x,np.nan)
    u=np.full(tr.sum(),np.nan)
    old=f.e.read(f.OUT/"choice.json")
    assert old["training_choices"]["current"]["selected"]["features"]=="need"
    assert old["training_choices"]["current"]["selected"]["ridge"]==1000
    for k in range(5):
        assert old["bases"][k]==f.e.sha(base.file(k))
        ix,raw,v,contrib,_=parts(data,k)
        rows=pos[ix]
        assert (rows>=0).all() and np.isnan(u[rows]).all()
        x[rows],u[rows],h[rows]=raw,v,contrib
    assert np.isfinite(x).all() and np.isfinite(h).all()
    with np.load(f.OUT/"calibration.npz") as p:
        np.testing.assert_array_equal(p["current_oof"],u)
        np.testing.assert_array_equal(p["folds"],data[7][tr])
    return x,u,h,data[3][tr],data[7][tr]

def matrix(w,kind):
    if kind=="fixed":return np.vstack((w,np.zeros((K,K))))
    if kind=="diagonal":return np.vstack((w[:K],np.diag(w[K:])))
    if kind=="full":return w.reshape(K+1,K)
    raise ValueError(kind)

def project(g,kind):
    if kind=="fixed":return g[0]
    if kind=="diagonal":return np.r_[g[0],np.diag(g[1:])]
    return g.ravel()

def objective(w,kind,X,u,h,y,s,ridge):
    r=expit(X@matrix(w,kind))
    v=s*(u+np.einsum("ij,ij->i",h,2*r-1))
    loss=np.logaddexp(0.,(1-2*y)*v).sum()+.5*ridge*(w@w)
    g=X.T@(((expit(v)-y)*s)[:,None]*h*(2*r*(1-r)))
    return loss,project(g,kind)+ridge*w

def predict(W,X,u,h,s):
    a=2*expit(X@W)
    return s*(u+(h*(a-1.)).sum(1)),a

def solve(kind,X,u,h,y,s,ridge):
    diag=project(.25*(X**2).T@((h*s[:,None])**2),kind)
    step=1./np.sqrt(diag+ridge)
    def fun(c):
        loss,grad=objective(c*step,kind,X,u,h,y,s,ridge)
        return loss,grad*step
    out=minimize(fun,np.zeros(len(step)),jac=True,method="L-BFGS-B",
                 options=dict(ftol=1e-13,gtol=1e-8,maxiter=400,maxls=50))
    if not out.success:raise RuntimeError(out.message)
    assert np.max(abs(out.jac))<2e-3
    return matrix(out.x*step,kind)

def check_grad():
    rng=np.random.default_rng(7717)
    x=np.c_[np.ones(40),rng.normal(size=(40,K))]
    u=rng.normal(size=40)
    h=rng.normal(size=(40,K))
    y=rng.integers(2,size=40)
    s=rng.uniform(.5,1.5,size=40)
    for kind,n in (("fixed",K),("diagonal",2*K),("full",K*(K+1))):
        w=rng.normal(0,.1,size=n)
        args=kind,x,u,h,y,s,3.
        _,d=objective(w,*args)
        num=np.array([(objective(w+q,*args)[0]-objective(w-q,*args)[0])/2e-5 for q in 1e-5*np.eye(n)])
        np.testing.assert_allclose(num,d,rtol=0,atol=2e-8)
        v,_=predict(matrix(w,kind),x,u,h,s)
        flipped,_=predict(matrix(w,kind),x,-u,-h,s)
        np.testing.assert_array_equal(v,-flipped)
        np.testing.assert_array_equal(predict(matrix(w*0,kind),x,u,h,s)[0],s*u)

def inputs(x,u,y,train):
    mu=x[train].mean(0)
    sd=x[train].std(0)
    z=(x-mu)/sd
    # The old scalar is fitted once for each training split and then held fixed.
    w=prev.solve(z[train],u[train],y[train],1000)
    return np.c_[np.ones(len(u)),z],prev.rate(w,z),mu,sd,w

def options(m):
    families=["fixed"] if m=="fixed" else plan["families"]
    return [(kind,reg) for kind in families for reg in plan["ridge"]]

def train(data):
    check_grad()
    x,u,h,y,folds=table(data)
    methods=list(plan["methods"])
    cv={m:np.full((len(options(m)),len(y)),np.nan) for m in methods}
    old=np.full(len(y),np.nan)
    for k in range(5):
        test=folds==k
        tr=~test
        X,scale,_,_,_=inputs(x,u,y,tr)
        old[test]=scale[test]*u[test]
        tx,tu,th,ty=X[tr],u[tr],h[tr],y[tr]
        for m in methods:
            s=np.ones(len(y)) if m=="axis" else scale
            for j,(kind,reg) in enumerate(options(m)):
                w=solve(kind,tx,tu,th,ty,s[tr],reg)
                cv[m][j,test]=predict(w,X[test],u[test],h[test],s[test])[0]
        print("Grouped calibration fold",k,"done",flush=True)
    X,s,mu,sd,w0=inputs(x,u,y,np.ones(len(y),bool))
    with np.load(f.OUT/"calibration.npz") as p:
        np.testing.assert_allclose(w0,p["current_w"],atol=1e-8,rtol=0)
        np.testing.assert_allclose(mu,p["mean"][:K],atol=1e-10,rtol=0)
        np.testing.assert_allclose(sd,p["sd"][:K],atol=1e-10,rtol=0)
        w0=p["current_w"]
        mu,sd=p["mean"][:K],p["sd"][:K]
        X=np.c_[np.ones(len(u)),(x-mu)/sd]
        s=2*expit(X@w0)
    saved=dict(mu=mu,sd=sd,scalar=w0,axes=codes)
    report=dict(plan=plan,train_votes=len(y),training_prompts=len(set(data[0][data[7]>=0])),
        bases=[f.e.sha(base.file(k)) for k in range(5)],training_script=f.e.sha(HERE/"train.py"),
        oof_loss=float(f.e.fit.nll(y,u).mean()),scalar_cv_loss=float(f.e.fit.nll(y,old).mean()),
        chosen={},grid={})
    for m in methods:
        assert np.isfinite(cv[m]).all()
        risks=f.e.fit.nll(y,cv[m]).mean(1)
        grid=[dict(kind=a,ridge=b,loss=float(v)) for (a,b),v in zip(options(m),risks)]
        j=int(np.argmin(risks))
        kind,reg=options(m)[j]
        report["grid"][m]=grid
        report["chosen"][m]=grid[j]
        saved[m]=solve(kind,X,u,h,y,np.ones(len(y)) if m=="axis" else s,reg)
        print(m,grid[j],flush=True)
    dest=OUT/"selection.json"
    if dest.exists():
        prior=f.e.read(dest)
        assert prior["plan"]==plan and prior["bases"]==report["bases"]
        assert all((prior["chosen"][m]["kind"],prior["chosen"][m]["ridge"])==
                   (r["kind"],r["ridge"]) for m,r in report["chosen"].items())
    f.e.save_npz(OUT/"model.npz",**saved)
    report["model_sha"]=f.e.sha(OUT/"model.npz")
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    with threadpool_limits(1):train(f.source()[0])
