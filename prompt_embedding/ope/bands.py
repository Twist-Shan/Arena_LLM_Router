"""Simultaneous prompt-level uncertainty for the entire grid and exploratory frontier."""
import numpy as np
from estimate import OUT, LABELS, table, threadpool_limits

def band(x,rng):
    # Standardized Gaussian cluster multiplier bootstrap. One multiplier per
    # unique prompt, shared across methods, budgets and both estimators.
    n=x.shape[-1]
    mean=x.mean(axis=-1)
    se=x.std(axis=-1,ddof=1)/np.sqrt(n)
    centered=((x-mean[...,None])/(se[...,None]*np.sqrt(n*(n-1)))).reshape(-1,n)
    r=3000
    maxima=[]
    for _ in range(r//100):
        normed=centered@rng.standard_normal((n,100))
        maxima.extend(np.max(abs(normed),axis=0))
    critical=np.quantile(maxima,.95)
    return mean,mean-critical*se,mean+critical*se,critical

def run():
    rng=np.random.default_rng(1523)
    with np.load(OUT/'prompt_contributions.npz') as p:
        x=np.stack([p[q][:,:3,:] for q in ('ips','dr')])
        grid=p['budgets']
        cost=p['cost'][:,:3].mean(axis=-1)
    # The intervals cover both estimators and all three policy traces.
    mu,lo,hi,q=band(x,rng)
    rows=[]
    for i,method in enumerate(('ips','dr')):
        for j,label in enumerate(LABELS):
            # Count a policy only at or above the cap at which it was built.
            best=np.maximum.accumulate(mu[i,:,j])
            lower=np.maximum.accumulate(lo[i,:,j])
            upper=np.maximum.accumulate(hi[i,:,j])
            for h,b in enumerate(grid):
                k=np.argmax(mu[i,:h+1,j])
                assert np.isclose(mu[i,k,j],best[h]) and cost[k,j]<=b+1e-8
                rows.append(dict(estimator=method,method=label,budget=b,selected_cap=grid[k],
                   mean_spend=cost[k,j],value=best[h],low=lower[h],high=upper[h],
                   trace_low=lo[i,h,j],trace_high=hi[i,h,j],critical=q))
    table('envelope',rows)
    # Simultaneous inference on *original* paired contrasts, not a difference
    # of pointwise bounds and not a post-selection comparison of envelope values.
    gains=100*(x[:,:,2,:]-x[:,:,1,:])
    dm,dl,dh,crit=band(gains,rng)
    print('grid size',len(grid),'critical',q,crit)
    rows=[]
    for i,method in enumerate(('ips','dr')):
        print(method,'significant',int(((dl[i]>0)|(dh[i]<0)).sum()))
        for h,b in enumerate(grid):
            rows.append(dict(estimator=method,budget=b,value=dm[i,h],low=dl[i,h],
                             high=dh[i,h],critical=crit))
    table('simultaneous',rows)

if __name__=='__main__':
    with threadpool_limits(4):run()
