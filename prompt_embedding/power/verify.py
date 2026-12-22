"""Independent verification using full model utilities and the original vote-level OPE formulas."""
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from truth import Design,OUT,I,J,N,M,REQUESTED,SEED_SIM
from design_power import meanwin,batches
from evaluate import pseudo
from report import csvrows
def verify():
    with np.load(OUT/'panel.npz') as f:panel=dict(f)
    x=Design(5)
    x.check()
    coef={float(r['target']):float(r['coefficient']) for r in csvrows('exact') if r['cap']=='5'}
    with np.load(OUT/'draws_5_context.npz') as f:
        batch=1000 if str(f['device'])=='cuda' else 200
        draws=f['draws']
        levels=f['targets']
    rng=np.random.default_rng(np.random.SeedSequence([SEED_SIM,5]))
    u=rng.random((x.n,batch))
    cdf=x.e.cumsum(1)
    active=u<cdf[:,-1,None]
    location=active.ravel().cumsum().reshape(active.shape)[:,0]-1
    uniform=rng.random(active.sum())
    edge=(cdf<u[:,0,None]).sum(1)
    # Non-informative edges have zero residual contrast. Choose any such edge to check that property.
    other=next(j for j in range(len(I)) if j not in set(x.keep))
    idx=np.r_[x.keep,other][edge]
    a,b=I[idx],J[idx]
    eps=panel['e'][np.arange(x.n),idx]
    z=panel['plain']
    plain=expit(z[np.arange(x.n),a]-z[np.arange(x.n),b])
    chosen=active[:,0]
    err=[];truth=[]
    for target in REQUESTED:
        U=panel['full'].copy()
        shift=coef[target]*x.score[x.g]
        U[:,x.high]+=shift
        U[:,x.low]-=shift
        mean=meanwin(U)
        actual=x.c@(mean[:,x.high]-mean[:,x.low])
        truth.append(abs(actual-target))
        y=uniform[location]<expit(U[np.arange(x.n),a]-U[np.arange(x.n),b])
        y[~chosen]=False
        pts=[];begin=0
        for k,d,_ in batches():
            stop=begin+len(d['a'])
            sl=slice(begin,stop)
            d.update(a=a[sl],b=b[sl],y=y[sl].astype(float),r_plain=plain[sl],e_context=eps[sl])
            pts.append(np.stack([t[:,x.high]-t[:,x.low] for t in pseudo(d)[:2]]))
            begin=stop
        v=np.concatenate(pts,axis=1)
        actual=(v@x.delta)*(100/N)
        ci=np.quantile((x.B@v.T)*(100/N),[.025,.975],axis=0)
        pred=np.vstack((actual,ci)).T
        expected=draws[np.flatnonzero(levels==target)[0],0]
        err.append(abs(pred-expected).max())
    assert max(truth)<1.e-10 and max(err)<1e-4
    print('Maximum target calibration error, maximum OPE/interval difference',max(truth),max(err))
    assert len(csvrows('main'))==12
    for r in csvrows('main'):
        if float(r['target'])==0:assert abs(1-float(r['power'])-float(r['coverage']))<1e-12
    print('Checks passed')
if __name__=='__main__':
    with threadpool_limits(1):verify()
