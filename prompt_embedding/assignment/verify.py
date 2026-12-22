"""Independent audits of the rank solver, same-cost assignment and bootstrap."""
import csv,json
import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits
from evaluate import SRC,OUT,REPORT,batches,assign,quotas,ranks
from intervals import selected_counts

def check_prefix():
    rng=np.random.default_rng(5279)
    for n in (1,7,21,102):
        for delta in (np.ones(n),rng.integers(-3,4,n),rng.normal(size=n)):
            w=rng.multinomial(n,np.ones(n)/n,size=18)
            y=rng.normal(size=n)
            q=np.array([.03,.125,.33,.5,.8,.995])
            sums=selected_counts(w,ranks(delta),q)(y)
            for mult,row in zip(w,sums):
                expanded=np.repeat(np.arange(n),mult)
                ref=[assign(delta[expanded],p)@y[expanded] for p in q]
                np.testing.assert_allclose(row,ref,atol=1e-10,rtol=0)
            for p in (0.,1.,.3):
                np.testing.assert_allclose(assign(delta,p).sum(),n*p,atol=1e-12)

def run():
    check_prefix()
    old=list(csv.DictReader((SRC/'allocation.csv').open()))
    names=json.loads((SRC/'cohort.json').read_text())['models']
    with np.load(OUT/'contributions.npz') as p:
        B=p['grid'];ref={key:p[key] for key in ('ips','dr','weight')}
    seen=[];n=0;error=0.;jobs=0
    for k,d,scores in batches():
        g=d['g']
        size,m=d['held'].shape
        seen.extend(d['group_ids'].tolist())
        left,right=d['a'],d['b']
        obs=d['y']
        denom=d['e_context']*(m-1)
        for (a,b),pts in quotas(d,B).items():
            for h,q in pts:
                if B[h] not in REPORT:continue
                alpha=np.zeros(m)
                for row in old:
                    if int(row['fold'])==k and row['method']=='randomized' and float(row['budget'])==B[h]:
                        alpha[names.index(row['model'])]=float(row['share'])
                if alpha.sum()==0:
                    for row in old:
                        if int(row['fold'])==k and row['method']=='random' and float(row['budget'])==B[h]:
                            alpha[names.index(row['model'])]=float(row['share'])
                np.testing.assert_allclose(alpha.sum(),1.,atol=1e-10)
                for j in range(3):
                    if not j:
                        choose=np.tile(alpha,(size,1))
                    else:
                        diff=scores[j-1][:,b]-scores[j-1][:,a]
                        frac=assign(diff,q)
                        choose=np.zeros((size,m))
                        choose[:,a]=1-frac
                        choose[:,b]+=frac
                        if a!=b:
                            sol=linprog(-diff,A_eq=np.ones((1,size)),b_eq=[size*q],bounds=(0,1),method='highs')
                            assert sol.success
                            error=max(error,abs(sol.fun+frac@diff)/size)
                            jobs+=1
                    np.testing.assert_allclose(choose.mean(axis=0),alpha,rtol=0,atol=1e-11)
                    P=choose[g]
                    pa=P[np.arange(len(g)),left]
                    pb=P[np.arange(len(g)),right]
                    ips=(pa*obs+pb*(1.-obs))/denom
                    dr=(P*d['v_plain']).sum(axis=1)+(pa-pb)*(obs-d['r_plain'])/denom
                    w=(pa+pb)/denom
                    for key,v in [('ips',ips),('dr',dr),('weight',w)]:
                        grouped=np.bincount(g,weights=v)/np.bincount(g)
                        np.testing.assert_allclose(grouped,ref[key][h,j,n:n+size],rtol=0,atol=1e-10)
        n+=size
    assert sorted(seen)==list(range(9200)) and n==9200 and error<1e-8
    print('All folds, quotas, direct ballot estimators and tie tests verified.')
    print(jobs,'LP checks, largest predicted rate error',error)
if __name__=='__main__':
    with threadpool_limits(1):run()
