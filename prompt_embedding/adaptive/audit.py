"""Independent float64 replay of adaptive and static runs, including the batch history."""
from basis import (Frame,OUT,PRIOR,EXPLORE,REQUESTED,METHODS,RULES,write,np,threadpool_limits,
                   N,M,K,GROUPS)
from scipy.special import expit

def check(f,t,method,rule,prefix=''):
    with np.load(OUT/f'{prefix}{rule}_{method}_{t:g}.npz') as r:
        trace=r['trace'];ref=r['sample'][0];rng=np.random.default_rng(int(r['seed']))
    p=f.probabilities(t)
    plug=f.x.ref_gain if method=='dr' else 0.
    mu,h=f.moments(method,p)
    z=f.policy(method,rule,p if rule=='oracle' else None)
    count=np.zeros(K*GROUPS)
    obs=np.zeros_like(count)
    value=plug
    var=0.
    pred=0.
    stats=[]
    discrepancy=[]
    rank=f.order
    for step,ns in enumerate(f.batch_counts):
        if rule=='adaptive':
            s=np.sqrt((obs+PRIOR)/(count+PRIOR))[f.bin].reshape(z.shape)
            q=f.norm(z*s)*(1-EXPLORE)+EXPLORE*z
        else:q=z
        np.testing.assert_allclose(f.totals(q),1.,atol=2.e-12,rtol=0)
        np.testing.assert_allclose(q/z,trace[step].ravel()[f.bin].reshape(z.shape),atol=1.e-10)
        cdf=q.ravel()[rank].cumsum()
        u=rng.random((500,sum(ns)))[0]+np.repeat(np.arange(K),ns)
        v=rng.random((500,sum(ns)))[0]
        ix=rank[np.searchsorted(cdf,u,side='right')]
        row,pair=np.unravel_index(ix,p.shape)
        np.testing.assert_array_equal(f.fold[row],np.repeat(np.arange(K),ns))
        y=v<p[row,pair]
        m=f.m[row,pair]
        a,b=f.a[row,pair],f.b[row,pair]
        signed=np.where(y,a,b)
        if method=='dr':signed-=a*m+b*(1-m)
        # Independently multiply the two stages of the sampling probability.
        mass=q.sum(1)
        e=q[row,pair]/mass[row]
        scores=100*f.x.weight[row]*f.x.delta[f.x.g[row]]*signed/(N*(M-1)*mass[row]*e)
        for k in range(K):
            v=scores[f.fold[row]==k]
            value+=v.sum()/f.counts[k]
            var+=v.var(ddof=1)*ns[k]/f.counts[k]**2
        sq=float(np.sum((f.totals(h/q)-mu**2)*ns/f.counts**2))
        stats.append(sq)
        pred+=sq
        if rule=='adaptive':
            group=f.bin[ix]
            norm=f.second(method,f.m)[row,pair]
            count+=np.bincount(group,minlength=K*GROUPS)
            obs+=np.bincount(group,signed**2/norm,minlength=K*GROUPS)
    raw=np.r_[value,var,pred,stats]
    error=abs(raw-ref).max()
    assert error<1.e-8,(rule,t,method,error)
    return dict(method=method,rule=rule,target=t,run='precision' if prefix else 'initial',max_error=error)
if __name__=='__main__':
    with threadpool_limits(1):
        f=Frame()
        rows=[]
        for t in REQUESTED:
            for m in METHODS:
                for r in RULES:
                    rows.append(check(f,t,m,r))
                    if t==1 and (OUT/f'extra_{r}_{m}_1.npz').exists():
                        rows.append(check(f,t,m,r,'extra_'))
            print('replayed gain',t,flush=True)
        print('runs',len(rows),'max error',max(r['max_error'] for r in rows))
        write('audit',rows)
