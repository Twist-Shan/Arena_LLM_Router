"""Fit a ranking score per model pair and a soft, quota-constrained policy per budget."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize,brentq
from threadpoolctl import threadpool_limits
from data import SRC,OUT,GRID,batches,quotas,cf,table

RIDGE=.1
PARTNERS=32
PAIR_SEED=3613

def rank_loss(beta,dx,mass):
    # dx is oriented toward the prompt with the larger estimated gain.
    margin=dx@beta
    loss=mass@np.logaddexp(0.,-margin)+.5*RIDGE*(beta@beta)
    grad=dx.T@(-mass*expit(-margin))+RIDGE*beta
    return loss,grad

def rank_fit(X,u,seed):
    rng=np.random.default_rng(seed)
    n=len(X)
    x=np.repeat(np.arange(n),PARTNERS)
    z=(x+rng.integers(1,n,len(x)))%n
    gap=u[x]-u[z]
    dx=(X[x]-X[z])*np.sign(gap)[:,None]
    mass=np.abs(gap)
    if mass.sum()<1.e-12:return np.zeros(X.shape[1])
    mass/=mass.sum()
    sol=minimize(rank_loss,np.zeros(X.shape[1]),args=(dx,mass),method='L-BFGS-B',jac=True,
                 options=dict(ftol=1e-13,gtol=1e-8,maxiter=150))
    if not sol.success:raise RuntimeError(sol.message)
    return sol.x

def soft_prob(scores,q):
    # Eliminate the intercept by solving mean(sigmoid(scores+c)) = q.
    center=logit(q)
    low,high=center-scores.max(),center-scores.min()
    if high-low<1.e-14:return np.full_like(scores,q)
    def balance(b):
        return expit(scores+b).mean()-q
    c=brentq(balance,low-1.e-7,high+1.e-7,xtol=1.e-12)
    return expit(scores+c)

def value_loss(beta,X,u,q):
    p=soft_prob(X@beta,q)
    s=p*(1.-p)
    # Differentiate through the quota-constrained intercept.
    der=s*(u-(s@u)/s.sum())
    norm=len(X)*q*(1.-q)
    loss=-((p-q)@u)/norm+.5*RIDGE*(beta@beta)
    grad=-(X.T@der)/norm+RIDGE*beta
    return loss,grad

def value_fit(X,gain,q):
    u=gain-gain.mean()
    u=u/max(np.mean(np.abs(u)),1e-12)
    sol=minimize(value_loss,np.zeros(X.shape[1]),args=(X,u,q),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=160,ftol=1e-12,gtol=1e-7,maxls=50))
    if not sol.success or np.max(np.abs(sol.jac))>1e-4:raise RuntimeError(sol.message)
    assert sol.fun<=1.e-8
    assert abs(soft_prob(X@sol.x,q).mean()-q)<1e-10
    return sol.x,sol.fun

def check_gradient():
    rng=np.random.default_rng(7433)
    x=rng.normal(size=(100,10))
    y=rng.normal(size=100)
    beta=rng.normal(size=10)*.4
    for f,args in [(rank_loss,(x,np.ones(len(x))/len(x)))]+[
                    (value_loss,(x,y,q)) for q in (.012,.228,.51,.99)]:
        _,g=f(beta,*args)
        step=np.eye(10)*1e-5
        numerical=[(f(beta+s,*args)[0]-f(beta-s,*args)[0])/(2.e-5) for s in step]
        np.testing.assert_allclose(g,numerical,atol=1e-7,rtol=1e-6)

def run():
    check_gradient()
    audit=[]
    for k,d,_ in batches():
        with np.load(OUT/f'inputs_{k}.npz') as inp:
            assert str(inp['fold_digest'])==cf.sha(SRC/f'fold_{k}.npz')
            X,T,reward=[inp[s] for s in ('X','T','reward')]
            logloss,control=inp['logloss'],inp['control']
            assert set(inp['train_ids']).isdisjoint(inp['test_ids'])
            assert len(inp['train_ids'])+len(inp['test_ids'])==9200
        n,m=logloss.shape
        # Score axes are the previous log-loss rule, ranking, policy value,
        # and a common-period linear Log-loss control.
        out=np.zeros((len(GRID),4,n))
        coeffs=np.zeros((len(GRID),2,10))
        lo=np.zeros(len(GRID),int);hi=lo.copy();share=np.zeros(len(GRID))
        for (a,b),pts in quotas(d,GRID).items():
            h,q=map(np.asarray,zip(*pts))
            lo[h],hi[h],share[h]=a,b,q
            if a==b:continue
            gain=reward[:,b]-reward[:,a]
            beta=rank_fit(X,gain,np.random.SeedSequence([PAIR_SEED,k,a,b]))
            coeffs[h,0]=beta
            out[h,0]=logloss[:,b]-logloss[:,a]
            out[h,1]=T@beta
            out[h,3]=control[:,b]-control[:,a]
            for i,frac in pts:
                w,loss=value_fit(X,gain,frac)
                coeffs[i,1]=w
                out[i,2]=T@w
                audit.append(dict(fold=k,budget=GRID[i],quota=frac,rank_norm=np.linalg.norm(beta),
                    value_norm=np.linalg.norm(w),penalized_improvement=-loss,n_train=len(X)))
        assert np.isfinite(out).all()
        np.savez_compressed(OUT/f'scores_{k}.npz',scores=out,coefficients=coeffs,
                    low=lo,high=hi,share=share,budgets=GRID,source=cf.sha(OUT/f'inputs_{k}.npz'))
        print('fold',k,'trained',sum(lo!=hi),'quota-specific policies',flush=True)
    table('training',audit)
if __name__=='__main__':
    with threadpool_limits(1):run()
