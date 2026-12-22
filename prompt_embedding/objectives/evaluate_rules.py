"""Calculate held-out paired IPS and DR using the frozen random allocation."""
import numpy as np
from threadpoolctl import threadpool_limits
from data import SRC,OUT,PREV,GRID,REPORT,batches,quotas,assign,pseudo,table,cf,NAMES
METHODS=('random','logloss','ranking','policy','linear_control')
ESTIMATORS=('ips','dr')
def records():
    for k,d,s in batches():
        with np.load(OUT/f'scores_{k}.npz') as f:
            assert str(f['source'])==cf.sha(OUT/f'inputs_{k}.npz')
            np.testing.assert_array_equal(f['budgets'],GRID)
            yield k,d,f['scores'],f['low'],f['high'],f['share']

def rewards(d):
    I,D,T=pseudo(d)
    Y={'ips':I,'dr':D,'weight':T}
    for mode in ['time','pooled']:
        Y['ips_'+mode],Y['dr_'+mode],_=pseudo(d,propensity=mode)
    for reg in ['bt','full']:
        Y['dr_'+reg]=pseudo(d,reg=reg)[1]
    for cap in (25,50):
        tmp=dict(d)
        tmp['e_context']=np.maximum(d['e_context'],1./(24*cap))
        Y['dr_cap'+str(cap)]=pseudo(tmp)[1]
    return Y

def point(stream=records,methods=METHODS,write=table,destination=OUT):
    report_idx=np.searchsorted(GRID,REPORT)
    which={h:i for i,h in enumerate(report_idx)}
    vals=[];extra=[];audit=[];foldrows=[]
    for k,d,score,lo,hi,quota in stream():
        n,m=d['held'].shape
        Y=rewards(d)
        G=len(GRID);J=len(methods)
        keep=('ips','dr','weight')
        arr={key:np.empty((G,J,n)) for key in keep}
        alt={key:np.empty((len(REPORT),J,n)) for key in Y if key not in keep}
        for (a,b),pairs in quotas(d,GRID).items():
            for h,q in pairs:
                assert (a,b,q)==(lo[h],hi[h],quota[h])
                P=np.array([np.full(n,q)]+[assign(x,q) for x in score[h]])
                shares=P.mean(axis=1)
                spend=d['cost'][a]+(d['cost'][b]-d['cost'][a])*shares
                assert abs(shares-q).max()<1e-11 and np.ptp(spend)<1e-10
                assert spend.max()<=GRID[h]+1e-10 and 0<=P.min() and P.max()<=1
                assert (((P[1:]-q)*score[h]).sum(1)>=-1e-9).all()
                audit.append(dict(fold=k,budget=GRID[h],n=n,base=NAMES[a],upgrade=NAMES[b] if a!=b else '',
                      share=q,spend=spend[0],max_share_error=abs(shares-q).max(),
                      max_spend_error=np.ptp(spend),**{v:shares[j] for j,v in enumerate(methods)}))
                for key,z in Y.items():
                    if key in arr:arr[key][h]=z[:,a]+P*(z[:,b]-z[:,a])
                    elif h in which:alt[key][which[h]]=z[:,a]+P*(z[:,b]-z[:,a])
                if h in which:
                    for j,name in enumerate(methods[1:],1):
                        foldrows.append(dict(fold=k,n=n,budget=GRID[h],method=name,
                            ips=100*(arr['ips'][h,j]-arr['ips'][h,0]).mean(),
                            dr=100*(arr['dr'][h,j]-arr['dr'][h,0]).mean(),
                            **{'changed_vs_'+methods[1]:abs(P[j]-P[1]).mean()}))
        vals.append(arr);extra.append(alt)
    p={key:np.concatenate([r[key] for r in vals],axis=2) for key in vals[0]}
    alt={key:np.concatenate([r[key] for r in extra],axis=2) for key in extra[0]}
    assert p['dr'].shape==(len(GRID),len(methods),9200)
    with np.load(PREV/'contributions.npz') as old:
        for key,y in p.items():
            np.testing.assert_allclose(y[:,:2],old[key][:,:2],rtol=0,atol=1e-10)
        spend=old['spend']
    sensitivity=[]
    for i,h in enumerate(report_idx):
        snips=p['ips'][h].sum(1)/p['weight'][h].sum(1)
        for j,name in enumerate(methods[1:],1):
            row=dict(budget=GRID[h],method=name,ips=100*(p['ips'][h,j]-p['ips'][h,0]).mean(),
                     dr=100*(p['dr'][h,j]-p['dr'][h,0]).mean(),snips=100*(snips[j]-snips[0]),
                     **{key:100*(v[i,j]-v[i,0]).mean() for key,v in alt.items()})
            sensitivity.append(row)
            if GRID[h] in (1,5,10):print(GRID[h],name,*[round(row[k],3) for k in ('ips','dr','snips')],flush=True)
    write('sensitivity',sensitivity);write('folds',foldrows);write('allocation',audit)
    np.savez_compressed(destination/'contributions.npz',budgets=GRID,cost=spend,**p)

if __name__=='__main__':
    with threadpool_limits(1):point()
