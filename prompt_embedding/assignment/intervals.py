"""Stratified paired prompt bootstrap. Re-enforce global per-fold quotas on each draw."""
import numpy as np
from threadpoolctl import threadpool_limits
from evaluate import DRAWS,SEED,OUT,REPORT,METHODS,EST,batches,quotas,pseudo,table,ranks


def selected_counts(w,ordered,shares):
    # Each row of w holds the resampling multiplicities of distinct prompts.
    # All duplicate prompts, including exact score ties, share the boundary lottery.
    order,last=ordered
    counts=np.cumsum(w[:,order],axis=1)[:,last]
    n=w.shape[1]
    assert (counts[:,-1]==n).all()
    count=np.c_[np.zeros(len(w)),counts]
    target=shares[None,:]*n
    assert np.all((target>0)&(target<n))
    row=np.arange(len(w))[:,None]
    end=np.searchsorted((counts+(n+1)*row).ravel(),target+(n+1)*row)-row*len(last)+1
    start=end-1
    size=count[row,end]-count[row,start]
    assert (size>0).all()
    frac=(target-count[row,start])/size
    assert frac.min()>=-1e-8 and frac.max()<=1+1e-8
    def prefix(v):
        cum=np.c_[np.zeros(len(w)),np.cumsum((w*v)[:,order],axis=1)[:,last]]
        lo=cum[row,start]
        return lo+frac*(cum[row,end]-lo)
    return prefix


def fold_boot(d,scores,grid,rng,R=DRAWS):
    n=len(d['held'])
    obs=pseudo(d)[:2]
    res=np.zeros((R+1,2,3,len(grid)))
    # First row is the original sample. This independently checks all point values.
    idx=np.arange(n)
    pairs=quotas(d,grid)
    plan=[]
    for (a,b),pts in pairs.items():
        h,q=map(np.asarray,zip(*pts))
        plan.append((a,b,h,q,[ranks(s[:,b]-s[:,a]) for s in scores]))
    for lo in range(0,R+1,100):
        hi=min(lo+100,R+1)
        draw=rng.integers(n,size=(hi-lo,n))
        if lo==0:draw[0]=idx
        w=np.bincount((draw+np.arange(hi-lo)[:,None]*n).ravel(),minlength=(hi-lo)*n).reshape(-1,n)
        total=[w@z for z in obs]
        for a,b,h,q,ordered in plan:
            for e,v in enumerate(total):
                res[lo:hi,e,0,h]=v[:,a,None]+q[None,:]*(v[:,b,None]-v[:,a,None])
            for j in range(2):
                if a==b:
                    res[lo:hi,:,j+1,h]=res[lo:hi,:,0,h]
                    continue
                prefix=selected_counts(w,ordered[j],q)
                for e,z in enumerate(obs):
                    res[lo:hi,e,j+1,h]=total[e][:,a,None]+prefix(z[:,b]-z[:,a])
    return res


def intervals(point,sample):
    # Max-t family covers all budgets, methods and both estimators together.
    # Forced single-model choices have exactly zero gain and no uncertainty in the contrast.
    se=sample.std(axis=0,ddof=1)
    active=se>1e-11
    z=np.divide(sample-point,se,out=np.zeros_like(sample),where=active)
    threshold=np.quantile(abs(z).reshape(len(sample),-1).max(1),.95)
    left,right=np.quantile(sample,[.025,.975],axis=0)
    left[~active]=right[~active]=point[~active]
    radius=threshold*np.where(active,se,0.)
    return se,left,right,point-radius,point+radius,threshold


def summarize(grid,cost,weight,original,sample):
    # Arrays are [estimator, policy, budget] after averaging across held-out prompts.
    s,lo,hi,low,high,crit=intervals(original,sample)
    gain=(original[:,1:]-original[:,:1])*100
    delta=(sample[:,:,1:]-sample[:,:,:1])*100
    gs,gl,gh,glo,ghi,gcrit=intervals(gain,delta)
    curves=[];diffs=[];front=[]
    for e,est in enumerate(EST):
        for j,policy in enumerate(METHODS):
            y=original[e,j]
            floor=np.maximum.accumulate(low[e,j])
            ceil=np.maximum.accumulate(high[e,j])
            for h,b in enumerate(grid):
                ix=e,j,h
                wt=weight[h,j]
                common=dict(estimator=est,policy=policy,budget=b)
                curves.append(dict(**common,cost=cost[h],value=y[h],se=s[ix],low=lo[ix],high=hi[ix],
                    simultaneous_low=low[ix],simultaneous_high=high[ix],ess=wt.sum()**2/(wt@wt),
                    n_positive=(wt>1e-10).sum(),mean_weight=wt.mean(),max_share=wt.max()/wt.sum()))
                best=int(np.argmax(y[:h+1]))
                front.append(dict(**common,selected_budget=grid[best],cost=cost[best],value=y[best],
                    low=floor[h],high=ceil[h]))
                if j:
                    z=e,j-1,h
                    diffs.append(dict(**common,cost=cost[h],gain_pp=gain[z],se=gs[z],
                        low=gl[z],high=gh[z],simultaneous_low=glo[z],simultaneous_high=ghi[z]))
    table('curves',curves);table('contrasts',diffs);table('pareto',front)
    table('budgets',[r for r in curves if r['budget'] in REPORT])
    table('gains',[r for r in diffs if r['budget'] in REPORT])
    print('simultaneous critical values for curves, gaps',crit,gcrit,flush=True)
    print('simultaneous exclusions of zero',int(((glo>1.e-9)|(ghi< -1.e-9)).sum()),flush=True)
    for r in diffs:
        if r['budget'] in REPORT and r['estimator']=='dr':
            print(f"{r['policy']:5s} {r['budget']:5.2f} {r['gain_pp']:+.2f} [{r['low']:+.2f},{r['high']:+.2f}]")
    np.savez_compressed(OUT/'bootstrap.npz',value=original,samples=sample,grid=grid,
                      value_critical=crit,gap_critical=gcrit,seed=SEED)

def run():
    with np.load(OUT/'contributions.npz') as p:
        grid=p['grid'];weight=p['weight'];cost=p['spend']
        original=np.stack([p[q].mean(axis=-1).T for q in EST])
    rng=np.random.default_rng(SEED)
    totals=np.zeros((DRAWS+1,2,3,len(grid)))
    n=0
    for k,d,scores in batches():
        totals+=fold_boot(d,scores,grid,rng)
        n+=len(d['held'])
        print('Completed fold',k,flush=True)
    assert n==9200
    totals/=n
    np.testing.assert_allclose(totals[0],original,atol=1e-10,rtol=0)
    summarize(grid,cost,weight,original,totals[1:])

if __name__=='__main__':
    with threadpool_limits(1):run()
