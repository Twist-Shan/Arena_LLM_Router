"""Check overlap and sidedness; recompute OPE from individual ballots, plus mix diagnostics."""
import numpy as np
from itertools import combinations
from estimate import OUT,ROOT,policies,table,stats,REPORT,threadpool_limits
from crossfit import source,sha,base,f
import csv,json

def verify():
    d,_,names=source()
    train=d[7]>=0
    pids=d[0][train]
    v=[json.loads(s) for s in (ROOT/'local/private/votes.jsonl').open(encoding='utf8') if '"train"' in s]
    np.testing.assert_array_equal(pids,[r['id'] for r in v])
    np.testing.assert_array_equal(d[3][train],[r['y'] for r in v])
    np.testing.assert_array_equal(np.array(names)[d[1][train]],[r['a'] for r in v])
    np.testing.assert_array_equal(np.array(names)[d[2][train]],[r['b'] for r in v])
    checks=[]
    with np.load(OUT/'alternative_contributions.npz') as cache:
        ref=dict(cache)
    n=0
    for k in range(5):
        with np.load(OUT/f'fold_{k}.npz') as inp:
            data=dict(inp)
        ix=data['g']
        rows=np.arange(len(ix))
        a,b,y=data['a'],data['b'],data['y']
        nc,m=data['held'].shape
        assert set(pids[d[7][train]==k]).isdisjoint(pids[d[7][train]!=k])
        wt=data['weight']
        np.testing.assert_allclose(np.bincount(ix,wt),1.)
        foldres=[]
        for q,(fixed,r,left,right,t,raw) in enumerate(policies(data,REPORT)):
            personalized=(1-t)*np.eye(m)[left]+t*np.eye(m)[right]
            shuffled=np.broadcast_to(personalized.mean(axis=0),(nc,m))
            np.testing.assert_allclose((shuffled@data['cost']).mean(),(personalized@data['cost']).mean())
            ps=[np.broadcast_to(np.eye(m)[fixed],(nc,m)),np.broadcast_to(r,(nc,m)),
                personalized,np.eye(m)[raw],shuffled]
            extra=[]
            for j,policy in enumerate(ps):
                Q=policy[ix]
                pa,pb=Q[rows,a],Q[rows,b]
                prop=data['e_context']
                R=data['r_plain']
                direct=(Q*data['v_plain']).sum(axis=1)
                omega=1./((m-1)*prop)
                ip=(pa*y+pb*(1-y))*omega
                dr=direct+(pa-pb)*(y-R)*omega
                w=(pa+pb)*omega
                # Independently swap display sides.
                np.testing.assert_allclose(dr,direct+(pb-pa)*((1-y)-(1-R))*omega,atol=1e-12)
                for name,val in [('ips',ip),('dr',dr),('weight',w),('cost',Q@data['cost'])]:
                    if j<4:
                        np.testing.assert_allclose(np.bincount(ix,wt*val),
                            ref[name][q,j,n:n+nc],atol=1e-10,rtol=0)
                trim=[direct+(pa-pb)*(y-R)*np.minimum(omega,lim) for lim in (25.,50.)]
                extra.append(np.vstack([np.bincount(ix,wt*value) for value in (ip,dr,*trim)]))
            foldres.append(np.asarray(extra))
        checks.append(np.asarray(foldres))
        n+=nc
        print('Verified',k,n,flush=True)
    assert n==9200
    allvals=np.concatenate(checks,axis=-1)
    rows=[]
    for i,b in enumerate(REPORT):
        for kind,x in enumerate(['ips','dr','dr_cap25','dr_cap50']):
            fixed,random,personal,raw,shuffled=allvals[i,:,kind,:]
            record=dict(budget=b,estimator=x,shuffled=shuffled.mean(),random=random.mean(),
                        personal=personal.mean(),vs_random_pp=100*(personal-random).mean(),
                        **stats((personal-shuffled)*100))
            rows.append(record)
            if b in (1.,5.,10.) and x=='dr':
                print(b,'DR model shares shuffled',round(shuffled.mean()*100,2),
                      'vs shuffled pp',*(round(record[k],2) for k in ('value','low','high')))
    table('shuffled',rows)
    print('All reported budgets verified directly from ballots.')

if __name__=='__main__':
    with threadpool_limits(1):verify()
