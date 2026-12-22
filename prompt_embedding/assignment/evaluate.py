"""Lock every random-policy quota. Rank only by out-of-fold predicted gains."""
import csv,json
import numpy as np
from threadpoolctl import threadpool_limits
from embedding import SRC,OUT,cf
from estimate import REPORT,pseudo,Comparison
METHODS=['random','ten','full']
EST=['ips','dr']
DRAWS=3000
SEED=7489

def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def batches():
    for k in range(5):
        with np.load(SRC/f'fold_{k}.npz') as f, np.load(OUT/f'ten_{k}.npz') as z:
            assert str(z['source'])==cf.sha(SRC/f'fold_{k}.npz')
            np.testing.assert_array_equal(z['group_ids'],f['group_ids'])
            yield k,dict(f),[z['score'],f['held']]

def quotas(d,B):
    curve=Comparison(d['cost'],d['calibration']).random
    result={}
    for h,b in enumerate(B):
        w=curve.policy(b,len(d['cost']))[0]
        ids=np.flatnonzero(w>1e-12)
        assert len(ids) in (1,2)
        i,j=sorted((ids[0],ids[-1]),key=lambda t:d['cost'][t])
        share=float(w[j]) if i!=j else 0.
        assert np.isclose(w@d['cost'],min(b,curve.x[-1]),atol=1e-10)
        result.setdefault((int(i),int(j)),[]).append((h,share))
    return result

def ranks(delta):
    order=np.argsort(-delta,kind='stable')
    last=np.flatnonzero(np.r_[np.diff(delta[order])!=0,True])
    return order,last

def assign(delta,quota):
    # All prompts in an exact tie at the quota boundary receive the same probability.
    order,last=ranks(delta)
    starts=np.r_[0,last[:-1]+1]
    counts=last+1-starts
    p=np.clip((len(delta)*quota-starts)/counts,0.,1.)
    ans=np.empty(len(order))
    ans[order]=np.repeat(p,counts)
    return ans

def get_scores(d,scores):
    I,D,T=pseudo(d)
    out=dict(ips=I,dr=D,weight=T,ten_prediction=scores[0],full_prediction=scores[1])
    for mode in ['time','pooled']:
        out['ips_'+mode],out['dr_'+mode],_=pseudo(d,propensity=mode)
    for reg in ['bt','full']:
        out['dr_'+reg]=pseudo(d,reg=reg)[1]
    for limit in [25,50]:
        tmp=dict(d)
        tmp['e_context']=np.maximum(d['e_context'],1./(24*limit))
        out['dr_cap'+str(limit)]=pseudo(tmp)[1]
    return out

def points(B):
    names=json.loads((SRC/'cohort.json').read_text())['models']
    allocation=[];folds=[]; blocks=[]; extras=[]
    reported=np.searchsorted(B,REPORT)
    assert np.array_equal(B[reported],REPORT)
    lookup={n:i for i,n in enumerate(reported)}
    errors=[]
    for k,d,scores in batches():
        n,m=d['held'].shape
        vals=get_scores(d,scores)
        ret={key:np.zeros((len(B),3,n)) for key in ('ips','dr','weight')}
        sub={key:np.zeros((len(REPORT),3,n)) for key in vals if key not in ret}
        for (a,b),points_ in quotas(d,B).items():
            delta=[s[:,b]-s[:,a] for s in scores]
            for h,q in points_:
                weights=np.array([np.full(n,q)]+[assign(z,q) for z in delta])
                shares=weights.mean(axis=1)
                cost=d['cost'][a]+(d['cost'][b]-d['cost'][a])*shares
                errors.append([abs(shares-q).max(),np.ptp(cost)])
                assert cost.max()<=B[h]+1e-10 and np.min(weights)>=0 and np.max(weights)<=1
                for j,z in enumerate(delta):
                    assert (weights[j+1]-q)@z >= -1e-9
                for key,v in vals.items():
                    if key in ret:
                        ret[key][h]=v[:,a]+weights*(v[:,b]-v[:,a])
                    elif h in lookup:
                        sub[key][lookup[h]]=v[:,a]+weights*(v[:,b]-v[:,a])
                allocation.append(dict(fold=k,budget=B[h],n=n,base=names[a],upgrade=names[b] if a!=b else '',
                    upgrade_fraction=q,ten_fraction=shares[1],full_fraction=shares[2],
                    spend=cost[0],ten_spend=cost[1],full_spend=cost[2]))
                if h in lookup:
                    for j,method in enumerate(METHODS[1:],1):
                        folds.append(dict(fold=k,budget=B[h],method=method,n=n,
                           ips_pp=100*(ret['ips'][h,j]-ret['ips'][h,0]).mean(),
                           dr_pp=100*(ret['dr'][h,j]-ret['dr'][h,0]).mean(),
                           share_reassigned=np.abs(weights[j]-q).mean(),
                           rank_disagreement=np.abs(weights[1]-weights[2]).mean()))
        blocks.append(ret);extras.append(sub)
    err=np.max(errors,axis=0)
    print('Largest share and cost discrepancies',err,flush=True)
    assert np.max(err)<1e-10
    p={key:np.concatenate([r[key] for r in blocks],axis=-1) for key in blocks[0]}
    alt={key:np.concatenate([r[key] for r in extras],axis=-1) for key in extras[0]}
    with np.load(SRC/'prompt_contributions.npz') as old:
        np.testing.assert_array_equal(B,old['budgets'])
        for key in p:
            np.testing.assert_allclose(p[key][:,0],old[key][:,1],atol=1e-10,rtol=0)
        spent=old['cost'][:,1].mean(axis=1)
    assert p['dr'].shape==(len(B),3,9200)
    table('allocation',sorted(allocation,key=lambda r:(r['budget'],r['fold'])))
    table('by_fold',sorted(folds,key=lambda r:(r['budget'],r['method'],r['fold'])))
    sensitivity=[]
    for i,h in enumerate(reported):
        for j,method in enumerate(METHODS[1:],1):
            w=p['weight'][h]
            sn=p['ips'][h].sum(axis=1)/w.sum(axis=1)
            sensitivity.append(dict(budget=B[h],method=method,spend=spent[h],
                ips_pp=100*(p['ips'][h,j]-p['ips'][h,0]).mean(),
                dr_pp=100*(p['dr'][h,j]-p['dr'][h,0]).mean(),snips_pp=100*(sn[j]-sn[0]),
                **{key+'_pp':100*(v[i,j]-v[i,0]).mean() for key,v in alt.items()}))
    table('sensitivity',sensitivity)
    np.savez_compressed(OUT/'contributions.npz',grid=B,spend=spent,**p)

if __name__=='__main__':
    with threadpool_limits(1):
        with np.load(SRC/'prompt_contributions.npz') as old:points(old['budgets'])
        for r in csv.DictReader((OUT/'sensitivity.csv').open()):
            print(r['budget'],r['method'],*[round(float(r[key]),3) for key in ['ips_pp','dr_pp','snips_pp']])
