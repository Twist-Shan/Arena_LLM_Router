"""Compare top-K model selection with a fixed population and 28 uniform opponents."""
from unconstrained import root,out,base,fit,mw,avg,fit_probs
import json,sys,csv
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
Ks=[2,3,5,10,29]
def run():
    ids,a,b,y,tags,_,_,fold,*_=fit.load_data()
    tr=np.flatnonzero(fold>=0)
    d=np.load(root/'ope/design.npz')
    for nm,v in zip(('ids','a','b'),(ids,a,b)): np.testing.assert_array_equal(d[nm],v[tr])
    week=(d['t'].astype('datetime64[D]')-np.datetime64('2025-04-17')).astype(int)//7
    names=d['names'].tolist()
    pool=[j for j in range(len(names)) if min(np.bincount(week[(a[tr]==j)|(b[tr]==j)],minlength=15)[6:14])>=40]
    m=len(pool)
    keep=(week>=6)&np.isin(a[tr],pool)&np.isin(b[tr],pool)
    ix=tr[keep]; lookup=np.full(len(names),-1);lookup[pool]=np.arange(m)
    A,B=lookup[a[ix]],lookup[b[ix]]
    pairs=np.unique(np.sort(np.c_[A,B]),axis=0,return_counts=True)[1]
    keys,g,count=np.unique(ids[ix],return_inverse=True,return_counts=True)
    n=len(keys);w=1/count[g];weeks=np.minimum(week[keep]-6,7)
    f=fold[ix]; folds=np.zeros(n,int); folds[g]=f
    np.testing.assert_array_equal(folds[g],f)
    print('pool',m,len(ix),n,len(pairs),pairs.min(),flush=True)
    assert len(pairs)==m*(m-1)//2
    assert (m,n,len(ix))==(29,11911,12175)
    P=np.zeros((n,11),int)
    U=np.zeros((len(ix),m))
    order=[]; e=np.zeros(len(ix))
    sys.path.insert(0,str(base/'axis_scale'))
    import train as axis
    for k in range(5):
        val=f==k;ii=ix[val];groups,gg=np.unique(g[val],return_inverse=True)
        o=np.load(root/f'ope/outer_{k}.npz')
        np.testing.assert_array_equal(o['index'],np.flatnonzero(fold==k))
        pos=np.searchsorted(o['index'],ii)
        rank=np.argsort(-o['strength'][pool],kind='stable')
        order.append([names[pool[j]] for j in rank])
        P[groups,0]=rank[0]
        U[val]=o['plain'][pos][:,pool]
        raw=avg(mw(o['raw'][pos][:,pool]),gg)
        z=np.load(axis.f.path(k))
        assert set(ids[z['take']])==set(ids[(fold>=0)&(fold!=k)])
        arr=np.full((len(ids),10),np.nan);arr[z['index']]=z['values']
        ten=np.load(root/f'assignment/ten_{k}.npz')
        Z=avg((arr[ii]-ten['mu'])/ten['sd'],gg)
        simple=mw(np.c_[np.ones(len(Z)),Z]@ten['beta'][pool].T)
        for h,S in enumerate((raw,simple)):
            assert np.isfinite(S).all()
            for j,K in enumerate(Ks):
                P[groups,1+5*h+j]=rank[S[:,rank[:K]].argmax(1)]
        e[val],_=fit_probs(A,B,weeks,(d['lang'][keep]=='zh').astype(int),tags[ix],w,~val,val,m,'context')
    assert np.all(e>0)
    I=np.zeros((n,m));D=avg(mw(U),g);T=np.zeros_like(I)
    wt=w/e/(m-1)
    for c,other,win in [(A,B,y[ix]),(B,A,1-y[ix])]:
        np.add.at(I,(g,c),wt*win)
        np.add.at(T,(g,c),wt)
        np.add.at(D,(g,c),wt*(win-expit(U[np.arange(len(ix)),c]-U[np.arange(len(ix)),other])))
    ips,dr,weights=[np.take_along_axis(q,P,axis=1) for q in (I,D,T)]
    ref=np.load(out/'paired_29.npz')
    for name,mat in [('choice',P),('ips',ips),('dr',dr),('weight',weights)]:
        np.testing.assert_allclose(mat[:,[0,5,10]],ref[name],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(folds,ref['fold'])
    V=np.stack((ips,dr),axis=-1)
    delta=100*(V[:,1:]-V[:,[0]])
    assert np.all(delta[P[:,1:]==P[:,[0]]]==0)
    gain=delta.mean(0)
    rng=np.random.default_rng(7631)
    boot=np.zeros((4000,10,2))
    for k in range(5):
        x=delta[folds==k]
        for start in range(0,len(boot),100):
            draws=rng.integers(len(x),size=(100,len(x)))
            counts=np.bincount((draws+np.arange(100)[:,None]*len(x)).ravel(),minlength=100*len(x)).reshape(100,-1)
            boot[start:start+100]+=(counts@x.reshape(len(x),20)).reshape(100,10,2)/n
    ci=np.quantile(boot,[.025,.975],axis=0)
    se=boot.std(0,ddof=1)
    z=np.divide(boot-gain,se,out=np.zeros_like(boot),where=se>1e-10)
    crit=np.quantile(abs(z).max(axis=(1,2)),.95)
    rows=[]
    for j in range(10):
        p=P[:,j+1];changed=p!=P[:,0]
        both=changed[g]&(((A==p[g])&(B==P[g,0]))|((B==p[g])&(A==P[g,0])))
        covered=changed&((weights[:,0]>0)|(weights[:,j+1]>0))
        row=dict(policy=['full','ten'][j//5],K=Ks[j%5],switch=int(changed.sum()),covered=int(covered.sum()),direct=int(both.sum()))
        for h,t in enumerate(('ips','dr')):
            prev=boot[:,j-1,h] if j%5 else np.zeros(len(boot))
            lo,hi=np.quantile(boot[:,j,h]-prev,[.025,.975])
            row.update({t+'_value':V[:,j+1,h].mean()*100,t:gain[j,h],t+'_lo':ci[0,j,h],t+'_hi':ci[1,j,h],
               t+'_simlo':gain[j,h]-crit*se[j,h],t+'_simhi':gain[j,h]+crit*se[j,h],
               t+'_step':gain[j,h]-(gain[j-1,h] if j%5 else 0),t+'_steplo':lo,t+'_stephi':hi})
        rows.append(row)
        print(row['policy'],row['K'],row['switch'],row['covered'],row['direct'],*[round(row[t],4) for t in ['ips','ips_lo','ips_hi','dr','dr_lo','dr_hi','dr_simhi','dr_step','dr_steplo','dr_stephi']])
    print('first five by fold',[x[:5] for x in order])
    print('critical',crit,'29 vs 2',gain[4]-gain[0],np.quantile(boot[:,4]-boot[:,0],[.025,.975],axis=0))
    with (out/'topk.csv').open('w',newline='') as fobj:
        writer=csv.DictWriter(fobj,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'rankings.json').write_text(json.dumps(order,indent=2))
    np.savez_compressed(out/'topk.npz',choice=P,fold=folds,ips=ips,dr=dr,weights=weights,boot=boot,gain=gain,ci=ci,crit=crit)
if __name__=='__main__':
    with threadpool_limits(1):run()
