"""Rebuild full out-of-fold Arena match probabilities and the frozen 10D assignments."""
from pathlib import Path
import sys, json, csv
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'assignment'))
from evaluate import batches, quotas, assign, ranks, DRAWS, SEED
from embedding import SRC, OUT as PREV, cf, meanwin
from nuisance import fit_probs
OUT=ROOT/'local/power'
OUT.mkdir(exist_ok=True,parents=True)
NAMES=json.loads((SRC/'cohort.json').read_text())['models']
N=9200
M=len(NAMES)
I,J=np.triu_indices(M,1)
def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sources():
    raw,stamp,names=cf.source()
    ids,a,b,y,tags,_,_,f=raw[:8]
    ix=np.flatnonzero(f>=0)
    index=np.array([names.index(n) for n in NAMES])
    codes=np.full(len(names),-1)
    codes[index]=np.arange(M)
    with np.load(SRC/'design.npz') as p:
        np.testing.assert_array_equal(p['ids'],ids[ix])
        weeks=(p['t'].astype('datetime64[D]')-np.datetime64('2025-04-17')).astype(int)//7
        take=(weeks>=6)&(codes[a[ix]]>=0)&(codes[b[ix]]>=0)
        week=np.minimum(weeks[take]-6,7)
        zh=(p['lang'][take]=='zh').astype(int)
    rows=ix[take]
    uid,g,num=np.unique(ids[rows],return_inverse=True,return_counts=True)
    assert len(uid)==N and len(rows)==9362
    pair=np.full((M,M),-1)
    pair[I,J]=pair[J,I]=np.arange(len(I))
    A=codes[a[rows]];B=codes[b[rows]]
    wt=1./num[g]
    info=[];panel=[];offset=0
    for k,d,scores in batches():
        mask=f[rows]==k
        val=rows[mask]
        np.testing.assert_array_equal(A[mask],d['a'])
        np.testing.assert_array_equal(B[mask],d['b'])
        np.testing.assert_array_equal(wt[mask],d['weight'])
        np.testing.assert_array_equal(g[mask],d['group_ids'][d['g']])
        np.testing.assert_array_equal(y[val],d['y'])
        assert not set(g[mask])&set(g[~mask])
        local=pair[d['a'],d['b']]
        with np.load(SRC/f'outer_{k}.npz') as p:
            pos=np.searchsorted(p['index'],val)
            np.testing.assert_array_equal(p['index'][pos],val)
            U0=p['plain'][pos][:,index]
            U=p['logits'][pos][:,index]
        n=len(local);items=np.arange(n)
        for tag,u in [('plain',U0),('full',U)]:
            np.testing.assert_allclose(meanwin(u),d['v_'+tag],atol=1e-11)
            np.testing.assert_allclose(expit(u[items,d['a']]-u[items,d['b']]),d['r_'+tag],atol=1e-11)
        def fitted(mode):
            allprob=fit_probs(A,B,week,zh,tags[rows],wt,~mask,mask,M,mode,return_all=True)
            np.testing.assert_allclose(allprob.sum(1),1.,atol=1e-12)
            np.testing.assert_allclose(allprob[items,local],d['e_'+mode],atol=1e-10,rtol=1e-6)
            return allprob
        e=fitted('context');pooled=fitted('pooled')
        panel.append(dict(full=U,plain=U0,e=e,pooled=pooled,actual=local,
                   week=week[mask],zh=zh[mask],tags=tags[val],
                   weight=d['weight'],group=d['g']+offset,fold=np.full(n,k)))
        info.append(dict(fold=k,votes=n,unique=len(scores[0]),min_probability=e.min(),
                         max_probability=e.max(),max_e_error=abs(e[items,local]-d['e_context']).max()))
        offset+=len(scores[0])
        print('Rebuilt OOF match distribution',info[-1],flush=True)
    assert offset==N
    panel={key:np.concatenate([r[key] for r in panel]) for key in panel[0]}
    np.testing.assert_allclose(np.bincount(panel['group'],panel['weight']),1.,atol=1.e-12)
    table('design',info)
    np.savez(OUT/'panel.npz',**panel)

def plans(cap):
    rng=np.random.default_rng(SEED)
    weights=[];observed=[];folds=[];stats=[];signal=[]
    for k,d,scores in batches():
        plans_=quotas(d,[cap])
        ((a,b),points),=plans_.items()
        q=points[0][1]
        assert a!=b and 0<q<1
        gain=scores[0][:,b]-scores[0][:,a]
        n=len(gain)
        p=assign(gain,q)
        assert abs(p.mean()-q)<1e-12
        signal.append((rankdata(gain,method='average')-.5)/n-.5)
        observed.append(p-q)
        order,last=ranks(gain)
        starts=np.r_[0,last[:-1]+1]
        sizes=last+1-starts
        # Paired cluster bootstrap from the preceding assignment experiment. Row 0 is discarded.
        W=np.empty((DRAWS+1,n),dtype=np.float32)
        for l in range(0,DRAWS+1,100):
            r=min(l+100,DRAWS+1)
            draws=rng.integers(n,size=(r-l,n))
            counts=np.bincount((draws+np.arange(r-l)[:,None]*n).ravel(),minlength=(r-l)*n).reshape(-1,n)
            ordered=counts[:,order]
            inside=np.add.reduceat(ordered,starts,axis=1)
            before=inside.cumsum(1)-inside
            prob=np.clip((q*n-before)/np.maximum(inside,1),0.,1.)
            value=(np.repeat(prob,sizes,axis=1)-q)*ordered
            np.testing.assert_allclose(value.sum(1),0.,atol=1e-9)
            W[l:r,order]=value
        weights.append(W[1:])
        folds.append(np.full(n,k))
        stats.append(dict(fold=k,cap=cap,n=n,low=NAMES[a],high=NAMES[b],quota=q,spend=(1-q)*d['cost'][a]+q*d['cost'][b]))
    assert len(set((s['low'],s['high']) for s in stats))==1
    B=np.concatenate(weights,axis=1)
    delta=np.concatenate(observed)
    f=np.concatenate(folds)
    np.testing.assert_allclose(B.sum(1),0,atol=.0005)
    np.savez(OUT/f'policy_{cap}.npz',B=B,delta=delta,score=np.concatenate(signal),fold=f,low=a,high=b)
    return stats

if __name__=='__main__':
    with threadpool_limits(1):
        sources()
        table('quotas',[r for b in (5,1,10) for r in plans(b)])
