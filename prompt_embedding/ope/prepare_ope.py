"""Assemble overlap, per-fold cost table, training-only calibration scores, held-out outcomes."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import crossfit as cf
from design import ROOT, OUT, prices
from nuisance import fit_probs

def meanwin(u):
    return (expit(u[:,:,None]-u[:,None,:]).sum(2)-.5)/(u.shape[1]-1)

def average(x,g):
    out=np.zeros((g.max()+1,)+x.shape[1:])
    np.add.at(out,g,x)
    return out/np.bincount(g).reshape((-1,)+(1,)*(x.ndim-1))

def prepare():
    data,stamp,names=cf.source()
    trall=data[7]>=0
    ix=np.flatnonzero(trall)
    with np.load(OUT/'design.npz') as d:
        np.testing.assert_array_equal(d['names'],names)
        ids,a,b,t,zh,ti,ta,tb=[d[k] for k in ('ids','a','b','t','lang','ti','ta','tb')]
    for k,z in enumerate([ids,a,b]):np.testing.assert_array_equal(z,data[k][trall])
    t=t.astype('datetime64[D]')
    week=(t-np.datetime64('2025-04-17')).astype(int)//7
    assert (week.min(),week.max())==(0,14)
    price=prices()
    eligible=np.array([j for j,n in enumerate(names) if n in price and
        min(np.bincount(week[(a==j)|(b==j)],minlength=15)[6:14])>=40])
    m=len(eligible)
    assert m==25
    lookup=np.full(len(names),-1)
    lookup[eligible]=np.arange(m)
    aa,bb=lookup[a],lookup[b]
    take=(week>=6)&(aa>=0)&(bb>=0)
    gi=ix[take]
    weeks=np.minimum(week[take]-6,7)
    high=np.maximum(aa[take],bb[take]);low=np.minimum(aa[take],bb[take])
    ballots=np.zeros((m,m),int)
    np.add.at(ballots,(low,high),1)
    counts=ballots[np.triu_indices(m,1)]
    assert counts.min()>0
    uid,first,group,mult=np.unique(ids[take],return_index=True,return_inverse=True,return_counts=True)
    # Every unique prompt receives total weight one both for estimating e and evaluating V.
    weight=1./mult[group]
    folds=data[7][gi]
    assert len(set(zip(ids[take],folds)))==len(uid)
    yr=data[3][gi]
    labels=[names[j] for j in eligible]
    meta=dict(models=labels, start=str(t[take].min()), end=str(t[take].max()),
              weeks=np.bincount(weeks).tolist(), votes=int(take.sum()), prompts=len(uid),
              n_pairs=len(counts), pair_min=int(counts.min()), pair_max=int(counts.max()),
              pair_median=float(np.median(counts)),folds=[])
    rates=np.asarray([price[n] for n in labels])
    for k in range(5):
        use=data[7][ix]!=k
        tr,va=folds!=k,folds==k
        assert set(ids[take][tr]).isdisjoint(ids[take][va])
        # No output length of an evaluated prompt enters that fold's cost.
        nt=np.bincount(np.r_[a[use],b[use]],minlength=len(names))
        tokens=np.bincount(np.r_[a[use],b[use]],weights=np.r_[ta[use],tb[use]],minlength=len(names))
        cost=(rates[:,0]*ti[use].mean()+rates[:,1]*(tokens/nt)[eligible])/1000
        # Estimated propensity of the observed unordered pair among retained battles.
        pred={}
        for mode in ('context','time','pooled'):
            prob,seen=fit_probs(aa[take],bb[take],weeks,(zh[take]=='zh').astype(int),
                               data[4][gi],weight,tr,va,m,mode)
            pred['e_'+mode]=prob
        with np.load(OUT/f'outer_{k}.npz') as fit:
            sig=str(fit['signature'])
            assert sig==cf.sha(cf.f.path(k))+cf.sha(cf.base.file(k))+cf.sha(cf.Path(cf.axis.__file__))+cf.sha(cf.Path(cf.__file__))
            pos=np.searchsorted(fit['index'],gi[va])
            np.testing.assert_array_equal(fit['index'][pos],gi[va])
            scores=fit['logits'][pos][:,eligible]
            plain=fit['plain'][pos][:,eligible]
            global_strength=fit['strength'][eligible]
        calibration=np.full((len(data[0]),m),np.nan)
        for j in range(5):
            if j==k:continue
            with np.load(OUT/f'inner_utility_{k}_{j}.npz') as block:
                assert str(block['signature'])==sig
                assert (data[7][block['index']]==j).all()
                calibration[block['index']]=block['score'][:,eligible]
        assert np.isnan(calibration[gi[va]]).all() and np.isfinite(calibration[gi[tr]]).all()
        _,g=np.unique(ids[take][tr],return_inverse=True)
        calibration=average(meanwin(calibration[gi[tr]]),g)
        group_ids,g=np.unique(group[va],return_inverse=True)
        held=average(meanwin(scores),g)
        assert len(calibration)+len(held)==len(uid)
        for z in (held,calibration):np.testing.assert_allclose(z.mean(axis=1),.5,atol=1e-12)
        A,B=aa[take][va],bb[take][va]
        # A separate conditional BT (no scalar, discrimination or global gap term)
        # supplies the main DR outcome regression, independently of choice on held-out votes.
        for label,U in [('plain',plain),('bt',np.broadcast_to(global_strength,plain.shape)),('full',scores)]:
            rows=np.arange(len(A))
            pred['r_'+label]=expit(U[rows,A]-U[rows,B])
            pred['v_'+label]=meanwin(U)
        np.savez_compressed(OUT/f'fold_{k}.npz',a=A,b=B,y=yr[va],cost=cost,
             g=g,group_ids=group_ids,calibration=calibration,held=held,weight=weight[va],**pred)
        info=dict(k=k,train=len(calibration),held=len(held),votes=len(A),
                  unseen_pairs=int((seen==0).sum()),min_observed_prob=float(pred['e_context'].min()),
                  max_observed_prob=float(pred['e_context'].max()),
                  logloss={mode:float(np.average(-np.log(p),weights=weight[va]))
                       for mode,p in pred.items() if mode.startswith('e_')})
        meta['folds'].append(info)
        print(k,len(A),len(held),'unseen',info['unseen_pairs'],'e',info['logloss'],flush=True)
    (OUT/'cohort.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(1):prepare()
