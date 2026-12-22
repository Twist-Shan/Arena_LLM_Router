"""Independent checks on raw vote formulas and paired bootstrap for all report points."""
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from data import OUT,PREV,REPORT,GRID,DRAWS,SEED,assign,cf
from evaluate_rules import records,METHODS
from train_rules import soft_prob,check_gradient

def check():
    check_gradient()
    rng=np.random.default_rng(SEED)
    caps=np.searchsorted(GRID,REPORT)
    old=list(csv.DictReader((PREV/'allocation.csv').open()))
    with np.load(OUT/'contributions.npz') as p:
        scores={q:p[q][caps] for q in ('ips','dr','weight')}
    with np.load(OUT/'bootstrap.npz') as p: draws=p['sample']
    test_draw=[1,97,1437,3000]
    answer=np.zeros((len(test_draw),2,len(METHODS),len(caps)))
    seen=[];off=0
    for k,d,s,low,high,share in records():
        n=len(d['held'])
        with np.load(OUT/f'inputs_{k}.npz') as z, np.load(OUT/f'scores_{k}.npz') as p:
            z=dict(z)
            p={'coefficients':p['coefficients']}
            assert set(z['train_ids']).isdisjoint(z['test_ids'])
            np.testing.assert_array_equal(d['group_ids'],z['test_ids'])
            assert np.allclose(z['T']@p['coefficients'][:,0].T,s[:,1].T,atol=1e-11)
            assert np.allclose(z['T']@p['coefficients'][:,1].T,s[:,2].T,atol=1e-11)
            # Recheck all soft-quota fits against the training data and null rule.
            for h in range(len(GRID)):
                if high[h]==low[h]:continue
                q=share[h]
                prob=soft_prob(z['X']@p['coefficients'][h,1],q)
                assert abs(prob.mean()-q)<1e-10
                assert (prob-q)@(z['reward'][:,high[h]]-z['reward'][:,low[h]])>=-1.e-8
        seen.extend(d['group_ids'].tolist())
        sample=rng.integers(n,size=(DRAWS+1,n))[test_draw]
        g=d['g']
        first,second=d['a'],d['b']
        y=d['y']
        e=d['e_context']*24
        r=d['r_plain']
        for i,h in enumerate(caps):
            previous=next(t for t in old if int(t['fold'])==k and float(t['budget'])==GRID[h])
            a,b,q=low[h],high[h],share[h]
            assert abs(q-float(previous['upgrade_fraction']))<1e-13
            def contribution(P):
                highA=(first==b);highB=(second==b)
                pa=(1-P[g])*(first==a)+P[g]*highA
                pb=(1-P[g])*(second==a)+P[g]*highB
                ips=(pa*y+pb*(1-y))/e
                direct=(1-P[g])*d['v_plain'][:,a]+P[g]*d['v_plain'][:,b]
                dr=direct+(pa-pb)*(y-r)/e
                return np.stack([np.bincount(g,v)/np.bincount(g) for v in [ips,dr,(pa+pb)/e]])
            L=contribution(np.zeros(n))
            H=contribution(np.ones(n))
            for j in range(len(METHODS)):
                P=np.full(n,q) if not j else assign(s[h,j-1],q)
                cost=((1.-P)*d['cost'][a]+P*d['cost'][b]).mean()
                assert abs(cost-float(previous['spend']))<1e-10
                check=contribution(P)
                for u,key in enumerate(['ips','dr','weight']):
                    np.testing.assert_allclose(check[u],scores[key][i,j,off:off+n],atol=1e-10,rtol=0)
                for t,ix in enumerate(sample):
                    # Explicitly copy repeated prompts and sort from scratch, bypassing fast prefixes.
                    probs=np.full(n,q) if not j else assign(s[h,j-1,ix],q)
                    np.testing.assert_allclose(probs.mean(),q,atol=1e-13)
                    answer[t,:,j,i]+=((1.-probs)*L[:2,ix]+probs*H[:2,ix]).sum(axis=1)
        off+=n
    error=np.max(abs(answer/off-draws[np.array(test_draw)-1][:,:,:,caps]))
    assert sorted(seen)==list(range(9200)) and error<1e-10
    print('Ballot check passed. Largest bootstrap difference',error)
    for name in ['pareto','curves','contrasts','matched']:
        rows=list(csv.DictReader((OUT/(name+'.csv')).open()))
        assert all(float(r['low'])<=float(r['high']) for r in rows)
        print(name,len(rows))
    print('All verifications passed.')

if __name__=='__main__':
    with threadpool_limits(1):check()
