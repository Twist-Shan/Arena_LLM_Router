"""Evaluate three train-chosen policies. No optimization on OPE rewards."""
import csv, json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'local'/'ope'
sys.path.insert(0,str(ROOT/'cost_frontier'))
from frontier import Comparison
LABELS=['fixed','random','personal']
REPORT=np.array([.25,.5,1.,2.,3.,5.,7.,10.,12.,16.])
SEED=6389

def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def policies(d,budgets):
    """Fit a library of shadow prices from inner folds. No held-out labels or pair IDs here."""
    cost=d['cost']
    x=d['held']
    n,m=x.shape
    fit=Comparison(cost,d['calibration'])
    curve=fit.personal
    # Two pre-specified deployment variants: exact training-budget threshold, or
    # mix two adjacent trained rules to match the unlabeled batch's mean spend.
    # Keep the rule library fixed even if plotting extra points or calling a single budget.
    grid=np.unique(np.r_[np.geomspace(cost.min(),curve.x[-1],450),REPORT,cost.min()])
    slopes=np.r_[[v[0] for v in curve.steps],0.]
    thresholds=slopes[np.clip(np.searchsorted(curve.x,grid,side='right')-1,0,len(slopes)-1)]
    thresholds=np.r_[slopes[0]*1e4+1.,thresholds,0.]
    choices=np.vstack([(x-lam*cost).argmax(1) for lam in thresholds])
    expenses=cost[choices].mean(axis=1)
    assert (np.diff(expenses)>-1e-10).all()
    assert np.isclose(expenses[0],cost.min())
    out=[]
    for b in budgets:
        fixed=fit.fixed_at(b)
        r=fit.random.policy(b,m)[0]
        lam=slopes[max(0,np.searchsorted(curve.x,b,side='right')-1)]
        raw=(x-lam*cost).argmax(1)
        if b>=expenses[-1]:
            a=z=len(choices)-1
            frac=0.
        else:
            z=np.searchsorted(expenses,b,side='right')
            a=z-1
            frac=(b-expenses[a])/(expenses[z]-expenses[a])
        assert 0<=frac<=1
        out.append((fixed,r,choices[a],choices[z],frac,raw))
    return out

def pseudo(d,propensity='context',reg='plain'):
    """Estimated value per model and prompt, including DR residual and IPS weight."""
    g=d['g'];n,m=d['held'].shape
    A,B,Y=d['a'],d['b'],d['y']
    e=d['e_'+propensity]
    r=d['r_'+reg]
    w=d['weight']/((m-1)*e)
    I,T,D=np.zeros((3,n,m))
    np.add.at(D,g,d['v_'+reg]*d['weight'][:,None])
    for col,y,q in [(A,Y,r),(B,1-Y,1-r)]:
        np.add.at(I,(g,col),w*y)
        np.add.at(T,(g,col),w)
        np.add.at(D,(g,col),w*(y-q))
    return I,D,T

def evaluate(d,pol,extended):
    cost=d['cost']
    x=d['held']
    n,m=x.shape
    scores=dict(zip(('ips','dr','weight'),pseudo(d)))
    scores.update(cost=np.broadcast_to(cost,x.shape),pred=x)
    if extended:
        scores.update(dr_bt=pseudo(d,reg='bt')[1],dr_full=pseudo(d,reg='full')[1])
        for mode in ['time','pooled']:
            for name,v in zip(('ips','dr','weight'),pseudo(d,propensity=mode)):
                scores[name+'_'+mode]=v
    results={}
    index=np.arange(n)
    for key,y in scores.items():
        values=np.empty((len(pol),4,n))
        for j,(fixed,r,a,z,f,raw) in enumerate(pol):
            values[j,0]=y[:,fixed]
            values[j,1]=y@r
            values[j,2]=(1-f)*y[index,a]+f*y[index,z]
            values[j,3]=y[index,raw]
        results[key]=values
    return results

def stats(x):
    mu=x.mean()
    err=x.std(ddof=1)/np.sqrt(len(x))
    return dict(value=mu,se=err,low=mu-1.95996398454*err,high=mu+1.95996398454*err)

def process():
    files=[]
    for k in range(5):
        with np.load(OUT/f'fold_{k}.npz') as f:
            files.append(dict(f))
    # Include staircase changes and dense grid. No noisy results are removed or enveloped.
    jumps=np.unique(np.concatenate([d['cost'] for d in files]))
    jumps=jumps[(jumps>.205)&(jumps<16.)]
    grid=np.unique(np.r_[np.geomspace(.205,16,100),REPORT,jumps])
    targets=np.searchsorted(grid,REPORT)
    primary=[];sensitivity=[];foldrows=[];mixrows=[]
    names=json.loads((OUT/'cohort.json').read_text())['models']
    for k,d in enumerate(files):
        pol=policies(d,grid)
        result=evaluate(d,pol,False)
        primary.append(result)
        sub=evaluate(d,[pol[ix] for ix in targets],True)
        sensitivity.append(sub)
        n,m=d['held'].shape
        for ib,b in enumerate(REPORT):
            f,r,a,z,t,raw=pol[targets[ib]]
            share=(np.bincount(a,minlength=m)*(1-t)+np.bincount(z,minlength=m)*t)/n
            for j,w in enumerate((np.eye(m)[f],r,share)):
                spent=w@d['cost']
                assert abs(spent-sub['cost'][ib,j].mean())<1e-8 and spent<=b+1e-8
                for i in np.where(w>1e-10)[0]:
                    mixrows.append(dict(fold=k,budget=b,method=LABELS[j],model=names[i],
                            n_prompts=n,share=w[i],cost=d['cost'][i]))
            foldrows.append(dict(fold=k,budget=b,n=n,
                fixed_spend=sub['cost'][ib,0].mean(),random_spend=sub['cost'][ib,1].mean(),
                matched_spend=sub['cost'][ib,2].mean(),raw_spend=sub['cost'][ib,3].mean(),
                ips_pp=100*(sub['ips'][ib,2]-sub['ips'][ib,1]).mean(),
                dr_pp=100*(sub['dr'][ib,2]-sub['dr'][ib,1]).mean()))
        print('Scored fold',k,flush=True)
    assert sorted(np.concatenate([d['group_ids'] for d in files]).tolist())==list(range(9200))
    def merge(blocks):
        return {k:np.concatenate([r[k] for r in blocks],axis=-1) for k in blocks[0]}
    p=merge(primary)
    s=merge(sensitivity)
    for k in p:np.testing.assert_allclose(s[k],p[k][targets],atol=1e-10)
    np.savez_compressed(OUT/'prompt_contributions.npz',budgets=grid,**p)
    np.savez_compressed(OUT/'alternative_contributions.npz',budgets=REPORT,**s)
    table('folds',foldrows)
    table('allocation',mixrows)
    return p,s,grid

def summarize(p,s,grid):
    rows=[];gaps=[];checks=[];bootrows=[]
    rng=np.random.default_rng(SEED)
    for k,b in enumerate(grid):
        for j,name in enumerate(LABELS):
            w=p['weight'][k,j]
            common=dict(budget=b,method=name,mean_cost=p['cost'][k,j].mean(),
                mean_weight=w.mean(),ess=w.sum()**2/(w@w),matches=int((w>1e-10).sum()),
                max_weight=w.max(),max_share=w.max()/w.sum(),prediction=p['pred'][k,j].mean())
            for est in ('ips','dr'):
                rows.append(dict(**common,estimator=est,**stats(p[est][k,j])))
        for est in ('ips','dr'):
            for j in (1,0):
                diff=(p[est][k,2]-p[est][k,j])*100
                gaps.append(dict(budget=b,estimator=est,baseline=LABELS[j],**stats(diff)))
    n=p['ips'].shape[-1]
    # Simultaneous and pointwise checks across 10 prespecified reporting budgets.
    boot=3000
    vals=np.stack([100*(s[q][:,2]-s[q][:,1]) for q in ['ips','dr']])
    err=vals.std(axis=2,ddof=1)/np.sqrt(n)
    mu=vals.mean(axis=2)
    draws=np.empty((boot,2,len(REPORT)))
    for offset in range(0,boot,100):
        ix=rng.integers(n,size=(100,n))
        w=np.vstack([np.bincount(xx,minlength=n) for xx in ix])/n
        draws[offset:offset+100]=(w@vals.reshape(-1,n).T).reshape(100,2,-1)
    critical=np.quantile(np.max(abs(draws-mu)/err,axis=2),.95,axis=0)
    for i,b in enumerate(REPORT):
        for l,est in enumerate(('ips','dr')):
            lo,hi=np.quantile(draws[:,l,i],[.025,.975])
            bootrows.append(dict(budget=b,estimator=est,gain_pp=mu[l,i],bootstrap_lo=lo,
                bootstrap_hi=hi,simultaneous_lo=mu[l,i]-critical[l]*err[l,i],
                simultaneous_hi=mu[l,i]+critical[l]*err[l,i]))
        checks.append(dict(budget=b,raw_spend=s['cost'][i,3].mean(),
            **{q:100*(s[q][i,2]-s[q][i,1]).mean() for q in ('pred','ips','dr','dr_bt',
                 'dr_full','ips_time','dr_time','ips_pooled','dr_pooled')},
            **{'frozen_'+q:100*(s[q][i,3]-s[q][i,1]).mean() for q in ('ips','dr')},
            snips=100*np.diff(s['ips'][i,1:3].mean(1)/s['weight'][i,1:3].mean(1))[0]))
    table('curves',rows);table('gains',gaps);table('sensitivity',checks);table('bootstrap',bootrows)
    table('budgets',[r for r in rows if r['budget'] in REPORT])
    table('contrasts',[r for r in gaps if r['budget'] in REPORT])
    for r in gaps:
        if r['budget'] in REPORT and r['baseline']=='random':
            print(f"{r['budget']:5.2f} {r['estimator']:4} {r['value']:+6.2f} [{r['low']:+6.2f}, {r['high']:+6.2f}]")

if __name__=='__main__':
    with threadpool_limits(1):
        summarize(*process())
