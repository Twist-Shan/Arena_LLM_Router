"""Independently recover raw vote estimates and paired intervals from one replicate per cell."""
from pair_design import (Trial, MODES, OUT, PREV, CAP, REQUESTED, SEED_SIM, DRAW_SEED,
                         BOOT_SEED, N, M, I, J, np, coefficients, threadpool_limits,table)
from design_power import batches,meanwin
from scipy.special import expit
from evaluate import pseudo

def sample(x,batch):
    if x.resample:
        rng=np.random.default_rng(DRAW_SEED)
        u=rng.random((x.n,batch))[:,0]
        ids=np.empty(x.n,int)
        for k,ix in enumerate(x.strata):
            ids[ix]=ix[np.searchsorted(np.cumsum(x.rho[ix]),u[ix])]
        assert np.all(x.fold[ids]==x.fold)
        select=rng.integers(48,size=(x.n,batch))[:,0]
        edge=np.repeat(x.keep,1+((I[x.keep]==x.low)&(J[x.keep]==x.high)))[select]
        votes=rng.random((x.n,batch))[:,0]
        ep=(1.+((I[edge]==x.low)&(J[edge]==x.high)))/48.
        return ids,edge,ep,votes
    rng=np.random.default_rng(np.random.SeedSequence([SEED_SIM,CAP]))
    u=rng.random((x.n,batch))
    cdf=x.e.cumsum(1)
    active=u<cdf[:,-1,None]
    loc=active.ravel().cumsum().reshape(active.shape)[:,0]-1
    v=rng.random(active.sum())[loc]
    index=(cdf<u[:,0,None]).sum(1)
    # All excluded pairs have zero IPS and DR residual in the contrast.
    other=next(j for j in range(len(I)) if j not in set(x.keep))
    edge=np.r_[x.keep,other][index]
    ids=np.arange(x.n)
    ep=np.c_[x.e,np.ones(x.n)][ids,index]
    return ids,edge,ep,v

def iid_weights(x):
    rng=np.random.default_rng(BOOT_SEED)
    W=np.zeros((3000,x.n),dtype=np.int16)
    for ix in x.strata:
        for j in range(3000):
            W[j,ix]=np.bincount(rng.integers(len(ix),size=len(ix)),minlength=len(ix))
    return W.astype(float)

def audit(mode,z,coefs):
    x=Trial(mode)
    with np.load(OUT/f'draws_{CAP}_{mode}.npz') as f:
        bs=(500 if x.resample else 1000) if str(f['device'])=='cuda' else 200
        draws=f['draws'];levels=f['targets']
    ids,edge,e,u=sample(x,bs)
    a,b=I[edge],J[edge]
    R=z['plain']
    plain=expit(R[ids,a]-R[ids,b])
    if x.resample:
        W=iid_weights(x)
        direct=meanwin(R)
        plugin=x.c@(direct[:,x.high]-direct[:,x.low])
        scale=np.zeros(x.n)
        for ix in x.strata:
            counts=np.bincount(x.g[ix])
            pi=np.ones(N) if mode=='iid_candidate' else abs(x.delta)
            pi=pi/np.sum(pi[np.unique(x.g[ix])])
            scale[ix]=100*x.delta[x.g[ids[ix]]]/(N*len(ix)*pi[x.g[ids[ix]]])
            np.testing.assert_allclose(x.rho[ix],pi[x.g[ix]]/counts[x.g[ix]],rtol=1e-12)
    checks=[]
    for t in REQUESTED:
        U=z['full'].copy()
        du=coefs[CAP,t]*x.score[x.g]
        U[:,x.high]+=du;U[:,x.low]-=du
        V=meanwin(U)
        gain=x.c@(V[:,x.high]-V[:,x.low])
        assert abs(gain-t)<1.e-10
        y=(u<expit(U[ids,a]-U[ids,b])).astype(float)
        if x.resample:
            hh=((a==x.high)*y+(b==x.high)*(1-y))
            ll=((a==x.low)*y+(b==x.low)*(1-y))
            hm=((a==x.high)*plain+(b==x.high)*(1-plain))
            lm=((a==x.low)*plain+(b==x.low)*(1-plain))
            pts=np.stack([hh-ll,hh-ll-hm+lm],1)*(scale/((M-1)*e))[:,None]
            sims=np.vstack([pts.sum(0),W@pts])+np.array([0.,plugin])
        else:
            pieces=[];pos=0
            for k,d,_ in batches():
                sl=slice(pos,pos+len(d['a']))
                d.update(a=a[sl],b=b[sl],y=y[sl],r_plain=plain[sl],e_context=e[sl])
                pieces.append(np.stack([p[:,x.high]-p[:,x.low] for p in pseudo(d)[:2]],axis=1))
                pos=sl.stop
            sims=np.vstack((x.delta,x.B))@np.vstack(pieces)*(100/N)
        est=np.vstack([sims[:1],np.quantile(sims[1:],[.025,.975],axis=0)]).T
        ref=draws[np.flatnonzero(levels==t)[0],0]
        error=np.max(abs(est-ref))
        assert error<1.e-4,(mode,t,est,ref)
        checks.append(dict(mode=mode,target=t,max_error=error,truth_error=abs(t-gain)))
    print(mode,max(r['max_error'] for r in checks),flush=True)
    return checks
if __name__=='__main__':
    with threadpool_limits(3):
        with np.load(PREV/'panel.npz') as f:z=dict(f)
        coef=coefficients()
        table('audit',[r for m in MODES for r in audit(m,z,coef)])
