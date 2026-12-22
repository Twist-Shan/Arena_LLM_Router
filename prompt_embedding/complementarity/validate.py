"""External-to-formula checks using votes, plus selection profiles on the original 10 dimensions."""
from analysis import (ROOT,OUT,NAMES,I,J,N,M,B,P,SEED,DRAWS,draw_weights,batches,assign,diff,
                      write,basic_ci,plans,threadpool_limits,csv,np)
from scipy.special import expit
from scipy.optimize import linprog
import json

def load(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    models=json.loads((ROOT/'local/logloss_pilot/model_index.json').read_text())['models']
    mapping=np.array([models.index(n) for n in NAMES])
    with np.load(ROOT/'local/ope/design.npz') as data:
        use=(data['t']>='2025-05-29')&np.isin(data['a'],mapping)&np.isin(data['b'],mapping)
        ids,gid=np.unique(data['ids'][use],return_inverse=True)
        take=np.flatnonzero(use)
        assert len(take)==9362 and len(ids)==N
        left,right=data['a'][take],data['b'][take]
    ix=np.full((M,M),-1)
    ix[I,J]=ix[J,I]=np.arange(P)
    teams=np.empty(P,int)
    for pos,r in enumerate(load('pairs')):
        p=ix[NAMES.index(r['i']),NAMES.index(r['j'])]
        teams[p]=4-pos//60
    rng=np.random.default_rng(SEED)
    # Profiles use standardized predicted needs. No prompt strings or responses are saved.
    axes=list('KRMIFEGCVQ')
    profiles=np.zeros((P,3,len(axes)+1))
    direct=np.zeros((DRAWS+1,5,3))
    raw_n=np.zeros(5,int)
    errors=[]; checks=[]; stable=[]
    for k,d,(x,_) in batches():
        n=len(x); c=d['cost']; delta=diff(x); policy=(delta>delta.mean(0)).astype(float)
        w=draw_weights(n,rng)
        with np.load(ROOT/f'local/discrimination/features_{k}.npz') as f, np.load(ROOT/f'local/assignment/ten_{k}.npz') as fit:
            val=np.flatnonzero(np.isin(gid,d['group_ids']))
            np.testing.assert_array_equal(gid[val],d['group_ids'][d['g']])
            np.testing.assert_array_equal(left[val],mapping[d['a']])
            np.testing.assert_array_equal(right[val],mapping[d['b']])
            z=(f['values'][take[val]]-fit['mu'])/fit['sd']
            avg=np.zeros((n,10))
            np.add.at(avg,d['g'],z*d['weight'][:,None])
            logits=np.column_stack((np.ones(n),avg))@fit['beta'][mapping].T
            pred=(expit(logits[:,:,None]-logits[:,None,:]).sum(2)-.5)/(M-1)
            np.testing.assert_allclose(x,pred,atol=2e-12,rtol=0)
        for h,a in enumerate([policy,(delta>0).astype(float)]):
            profiles[:,h,0]+=a.sum(0)
            profiles[:,h,1:]+=a.T@avg
        profiles[:,2,0]+=n
        profiles[:,2,1:]+=avg.sum(0)
        # Does the chosen member win their actual duel? Condition on each observed pair
        # and use a random permutation of assignments within that pair as the baseline.
        ia,ib=d['a'],d['b']
        p=ix[ia,ib]; assert (p>=0).all()
        a=policy[d['g'],p]
        y=np.where(ia<ib,d['y'],1-d['y'])
        mass=w[:,d['g']]*d['weight']
        for j in range(P):
            u=np.flatnonzero(p==j)
            if not len(u):continue
            raw_n[teams[j]]+=len(u)
            # Retain sufficient statistics to pool across folds before centering.
            checks.append((j,mass[:,u]@np.column_stack([np.ones(len(u)),a[u],y[u],a[u]*y[u]])))
        # Validate the budget search against a separate LP for the selected pair.
        for b,ok,p,qi,spend,v,lo,hi,q,limit in plans(x,c):
            assert ok[p]
            obj=x[:,lo]-x[:,hi]
            constraint={} if np.isinf(b) else dict(A_ub=np.full((1,n),c[hi]-c[lo]),b_ub=[(b-c[lo])*n])
            res=linprog(obj,bounds=(0,1),method='highs',**constraint)
            assert res.success
            errors.append(abs(x[:,lo].mean()-res.fun/n-v[p]))
            if b==5.:
                pp=np.flatnonzero((I==7)&(J==11))[0]
                v0=x[:,11]-x[:,7]
                frac=(b-c[7])/(c[11]-c[7])
                a=assign(v0,frac)
                assert abs(qi[pp]+frac-1)<1e-10
                stable.append([n*frac,(a-frac)@v0,a@v0,(1-a)@v0])
    assert max(errors)<1e-9
    print('checked LPs, max error',len(errors),max(errors))
    q,g,top,rest=np.sum(stable,axis=0)
    np.testing.assert_allclose(g*100/N,.5445674964390815,atol=1.e-10)
    print('R1/Pro at $5',q/N,g*100/N,top*100/q,rest*100/(N-q))
    rows=[]
    for j in range(P):
        tmp=sum(v for p,v in checks if p==j)
        n,a,y,ay=tmp.T
        assert n[0]>0
        rnd=n-y-a+2*np.divide(a*y,n,out=np.zeros_like(n),where=n>0)
        choice=n-y-a+2*ay
        direct[:,teams[j]]+=np.column_stack((n,rnd,choice))
        for h,method in enumerate(['matched','unrestricted']):
            a=profiles[j,h];b=profiles[j,2]-a
            row=dict(i=NAMES[I[j]],j=NAMES[J[j]],method=method,i_count=int(a[0]),j_count=int(b[0]))
            for t,axis in enumerate(axes,1):
                row[axis+'_i_minus_j']=a[t]/a[0]-b[t]/b[0] if min(a[0],b[0])>0 else ''
            rows.append(row)
    write('profiles',rows)
    rows=[]
    for g in range(6):
        n,r,c=(direct[:,g] if g<5 else direct.sum(1)).T
        rows.append(dict(group=g+1 if g<5 else 'all',votes=raw_n[g] if g<5 else raw_n.sum(),
             random_pct=100*r[0]/n[0],picked_pct=100*c[0]/n[0],**basic_ci(100*(c-r)/n,'diff_pp')))
    write('direct_duels',rows)
    print(rows)
    # Validate against a separate run with exactly the same pair, quota and random baseline.
    old=[r for r in csv.DictReader((ROOT/'local/assignment/sensitivity.csv').open()) if r['method']=='ten']
    for r in load('budget'):
        if r['modal_folds']=='5' and r['modal_pair']=='deepseek-r1-0528 + gemini-2.5-pro':
            for rec in old:
                if r['budget']==rec['budget'] and abs(float(r['cost'])-float(r['budget']))<1e-10:
                    for a,b in [('dr','dr'),('ips','ips'),('pred','ten_prediction')]:
                        assert abs(float(r[a+'_vs_matched_pp'])-float(rec[b+'_pp']))<1e-9
                    print('Reproduced historical comparison:',r['budget'])
if __name__=='__main__':
    with threadpool_limits(3):main()
