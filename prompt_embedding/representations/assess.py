"""Reuse identical assignment, nuisance models, resampling and Pareto-band code."""
from learn import records, METHODS, table, OUT, DRAWS, SEED, np, threadpool_limits
from evaluate_rules import point
from bootstrap import run
CONTROLS=[(4,0),(5,0),(6,0),(2,4),(3,5),(3,6),(6,1),(5,1),(5,4)]

def logloss():
    # For predictive loss, resample prompt clusters but average over *ballots*.
    with np.load(OUT/'loss.npz') as p:
        loss,f,take,g=[p[k] for k in ('loss','fold','take','groups')]
    rows=[]
    for label,use in [('all',np.ones_like(take)),('overlap',take)]:
        obs=loss[use].mean(0)
        rng=np.random.default_rng(SEED)
        stats=np.zeros((DRAWS,loss.shape[1]+1))
        for k in range(5):
            ix=(f==k)&use
            _,pos=np.unique(g[ix],return_inverse=True)
            n=pos.max()+1
            agg=np.zeros((n,loss.shape[1]+1))
            np.add.at(agg,pos,np.c_[np.ones(ix.sum()),loss[ix]])
            for start in range(0,DRAWS,100):
                index=rng.integers(n,size=(100,n))
                w=np.bincount((index+np.arange(100)[:,None]*n).ravel(),minlength=100*n).reshape(100,n)
                stats[start:start+100]+=w@agg
        boot=stats[:,1:]/stats[:,:1]
        for j,name in enumerate(METHODS[1:]):
            for i,baseline in enumerate(METHODS[1:]):
                if j==i:continue
                lo,hi=np.quantile(boot[:,j]-boot[:,i],[.025,.975])
                rows.append(dict(cohort=label,n_votes=use.sum(),method=name,logloss=obs[j],
                      baseline=baseline,change=obs[j]-obs[i],low=lo,high=hi))
    table('logloss',rows)

if __name__=='__main__':
    with threadpool_limits(1):
        point(records,METHODS,table,OUT)
        logloss()
    with threadpool_limits(3):
        run(records,METHODS,table,OUT,CONTROLS)
