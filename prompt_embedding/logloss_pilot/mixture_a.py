"""Exploratory probability mixture. Tune on one training fold, evaluate fixed configuration on dev."""
import numpy as np
from scipy.special import expit,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from fit import load_data,blocks,OUT,dump_json,nll

def fwd(z,a,b,r,w):
    g=softmax(z@w,axis=1)
    u=expit(r[a]-r[b])
    p=np.clip((g*u).sum(1),1e-12,1-1e-12)
    return g,u,p

def objective(v,z,a,b,y,m,k,reg):
    r,w=v[:m*k].reshape(m,k),v[m*k:].reshape(-1,k)
    g,u,p=fwd(z,a,b,r,w)
    loss=-(y@np.log(p)+(1-y)@np.log1p(-p))
    dp=((p-y)/(p*(1-p)))[:,None]
    dw=z.T@(dp*g*(u-p[:,None]))
    dr=dp*g*u*(1-u)
    mat=np.stack([np.bincount(a,weights=e,minlength=m)-np.bincount(b,weights=e,minlength=m)
                  for e in dr.T],axis=1)
    rm=r.mean(axis=1,keepdims=True)
    offsets=r-rm
    strength,gate=reg
    loss+=.5*((rm**2).sum()+strength*(offsets**2).sum()+gate*(w**2).sum())
    return loss,np.r_[(mat+rm/k+strength*offsets).ravel(),(dw+gate*w).ravel()]

def check():
    gen=np.random.default_rng(3989)
    z=gen.normal(size=(27,4))
    v=gen.normal(size=27)
    args=(z,gen.integers(5,size=27),gen.integers(5,size=27),gen.integers(2,size=27),5,3,(2.,3.))
    _,g=objective(v,*args)
    for d in np.eye(len(v)):
        slope=(objective(v+d*1e-5,*args)[0]-objective(v-d*1e-5,*args)[0])/2e-5
        np.testing.assert_allclose(slope,d@g,atol=1e-6)

def train(data,k,penalty,train,test,plus,seed):
    ids,a,b,y=data[:4]
    m=max(a.max(),b.max())+1
    z=np.column_stack([np.ones(len(a)),*[x for name,x in plus.items() if name!="text"]])
    init=np.random.default_rng(seed).normal(scale=.14,size=(m+z.shape[1])*k)
    res=minimize(objective,init,args=(z[train],a[train],b[train],y[train],m,k,penalty),
                 jac=True,method="L-BFGS-B",options=dict(ftol=1.e-9,maxiter=250))
    if not res.success: raise RuntimeError(res.message)
    r=res.x[:m*k].reshape(m,k)
    w=res.x[m*k:].reshape(-1,k)
    p=fwd(z[test],a[test],b[test],r,w)[2]
    return p,r,w

def main():
    check()
    data=load_data()
    ids,a,b,y,_,_,_,folds,_,_=data
    fit=folds>0
    hold=folds==0
    tr=folds>=0
    blk,_=blocks(data,fit)
    trials=[]
    # Compact gate retains tags, request structure and predicted rubric scores.
    for k in [2,4]:
        for lam in [(8.,12.),(20.,30.)]:
            ps=[train(data,k,lam,fit,hold,blk,seed)[0] for seed in (4561,9833)]
            p=np.mean(ps,axis=0)
            trials.append((float(nll(y[hold],np.log(p)-np.log1p(-p)).mean()),k,lam))
            print(trials[-1],flush=True)
    best,k,lam=min(trials)
    blk,meta=blocks(data,tr)
    ps=[]
    for i,seed in enumerate((4561,9833)):
        p,r,w=train(data,k,lam,tr,~tr,blk,seed)
        ps.append(p)
        meta[f"r{i}"]=r
        meta[f"w{i}"]=w
    p=np.mean(ps,axis=0)
    np.savez(OUT/"mixture_weights.npz",**meta)
    result=dict(holdout_scores=trials,selected_k=k,selected_penalty=lam,holdout=best,
                dev_nll=float(nll(y[~tr],np.log(p)-np.log1p(-p)).mean()))
    dump_json(OUT/"mixture.json",result)
    print(result,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
