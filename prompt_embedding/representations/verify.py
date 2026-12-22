"""Independent checks on raw vote formulas and paired bootstrap for all report points."""
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from learn import OUT,PREV,REPORT,GRID,DRAWS,SEED,assign,cf,records,METHODS,NAMES,table

def check():
    audit=list(csv.DictReader((OUT/'allocation.csv').open()))
    assert len(audit)==1070 and len({(r['fold'],r['budget']) for r in audit})==1070
    for field in ['max_share_error','max_spend_error']:
        error=max(float(r[field]) for r in audit)
        print(field,error)
        assert error < 1e-12
    changes=[]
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
        with np.load(OUT/f'fit_{k}.npz') as z:
            assert set(z['train_ids']).isdisjoint(z['held_ids'])
            assert len(z['train_ids'])+len(z['held_ids'])==29951
            assert np.allclose(z['score'].mean(2),.5)
            assert [z['coef_'+m].shape for m in METHODS[1:4]]==[(52,w) for w in (11,385,395)]
        for h,v in enumerate(GRID):
            previous=next(r for r in old if int(r['fold'])==k and float(r['budget'])==v)
            assert previous['base']==NAMES[low[h]]
            if high[h]!=low[h]:assert previous['upgrade']==NAMES[high[h]]
            assert abs(share[h]-float(previous['upgrade_fraction']))<1e-13
            assert abs(d['cost'][low[h]]*(1-share[h])+d['cost'][high[h]]*share[h]-float(previous['spend']))<1e-11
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
            # How many distinct held prompts inform the reassignments after changing the inputs?
            for j,i0 in [(2,1),(3,1),(3,2)]:
                diff=np.abs(assign(s[h,j-1],q)-assign(s[h,i0-1],q))
                on=((first==a)|(first==b)|(second==a)|(second==b))
                both=((first==a)&(second==b))|((first==b)&(second==a))
                changes.append(dict(fold=k,budget=GRID[h],method=METHODS[j],baseline=METHODS[i0],n=n,
                       changed_mass=diff.sum(),changed_prompts=(diff>1.e-10).sum(),
                       exposed_prompts=len(set(g[on])),exposed_changed=len(set(g[on&(diff[g]>1.e-10)])),
                       head_to_head=len(set(g[both])),head_to_head_changed=len(set(g[both&(diff[g]>1.e-10)]))))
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
    table('switches',changes)
    for name in ['pareto','curves','contrasts','logloss']:
        rows=list(csv.DictReader((OUT/(name+'.csv')).open()))
        assert all(float(r['low'])<=float(r['high']) for r in rows)
        print(name,len(rows))
    for row in csv.DictReader((OUT/'contrasts.csv').open()):
        assert float(row['simultaneous_lo'])<=0<=float(row['simultaneous_hi'])
    for j in [2,3]:
        selected=[v for v in changes if v['budget']==5 and v['method']==METHODS[j] and v['baseline']=='ten']
        print(METHODS[j],{key:sum(r[key] for r in selected) for key in list(selected[0])[4:]})
    print('All verifications passed.')

if __name__=='__main__':
    with threadpool_limits(1):check()
