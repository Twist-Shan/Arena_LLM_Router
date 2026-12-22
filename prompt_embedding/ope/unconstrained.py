"""Unconstrained model selection on held-out Arena votes. Run from prompt_embedding."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'logloss_pilot'),str(base/'ope')]
import fit
from nuisance import fit_probs
root=base/'local'
out=root/'best_selection'
out.mkdir(exist_ok=True)
def mw(u):
    return (expit(u[:,:,None]-u[:,None,:]).sum(2)-.5)/(u.shape[1]-1)
def avg(a,g):
    z=np.zeros((g.max()+1,a.shape[1]))
    np.add.at(z,g,a)
    return z/np.bincount(g)[:,None]
def bootstrap(z,fold):
    rng=np.random.default_rng(7631)
    b=np.zeros((4000,z.shape[1]))
    for k in range(5):
        x=z[fold==k]
        for i in range(0,len(b),100):
            b[i:i+100]+=x[rng.integers(len(x),size=(100,len(x)))].sum(1)
    return np.quantile(b/len(z),[.025,.975],axis=0).T
def run():
    ids,a,b,y,tags,_,_,fold,*_=fit.load_data()
    tr=np.flatnonzero(fold>=0)
    d=np.load(root/'ope/design.npz')
    for nm,v in zip(('ids','a','b'),(ids,a,b)): np.testing.assert_array_equal(d[nm],v[tr])
    week=(d['t'].astype('datetime64[D]')-np.datetime64('2025-04-17')).astype(int)//7
    names=d['names'].tolist()
    active=[j for j in range(len(names)) if min(np.bincount(week[(a[tr]==j)|(b[tr]==j)],minlength=15)[6:14])>=40]
    old=[names.index(n) for n in json.loads((root/'ope/cohort.json').read_text())['models']]
    assert set(old)<=set(active)
    for pool in [active,old]:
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
        policies=['Global','Personalized','Ten']
        pi=np.zeros((n,3),int)
        U=np.zeros((len(ix),m));E={q:np.zeros(len(ix)) for q in ('context','time','pooled')}
        for k in range(5):
            val=f==k;ii=ix[val];groups,gg=np.unique(g[val],return_inverse=True)
            o=np.load(root/f'ope/outer_{k}.npz')
            np.testing.assert_array_equal(o['index'],np.flatnonzero(fold==k))
            pos=np.searchsorted(o['index'],ii)
            v=o['strength'][pool]
            pi[groups,0]=v.argmax()
            pi[groups,1]=avg(mw(o['raw'][pos][:,pool]),gg).argmax(1)
            U[val]=o['plain'][pos][:,pool]
            ten=np.load(root/f'assignment/ten_{k}.npz')
            tfile=root/f'ope/fold_{k}.npz'
            assert str(ten['source'])==hashlib.sha256(tfile.read_bytes()).hexdigest()
            if m==25:
                np.testing.assert_array_equal(groups,ten['group_ids'])
                pi[groups,2]=ten['score'].argmax(1)
            else:
                # recover held-out ten inputs from the exact saved outer fold features
                sys.path.insert(0,str(base/'axis_scale'))
                import train as axis
                z=np.load(axis.f.path(k))
                assert set(ids[z['take']])==set(ids[(fold>=0)&(fold!=k)])
                arr=np.full((len(ids),10),np.nan);arr[z['index']]=z['values']
                Z=avg((arr[ii]-ten['mu'])/ten['sd'],gg)
                assert np.isfinite(Z).all()
                beta=ten['beta']
                score=mw(np.c_[np.ones(len(Z)),Z]@beta[pool].T)
                pi[groups,2]=score.argmax(1)
                # check common prompts against original 25-model scores
                oldix=tr[(week>=6)&np.isin(a[tr],old)&np.isin(b[tr],old)]
                oldkeys=np.unique(ids[oldix])
                pp=np.searchsorted(keys[groups],oldkeys[ten['group_ids']])
                np.testing.assert_allclose(mw(np.c_[np.ones(len(pp)),Z[pp]]@beta[old].T),ten['score'],atol=1e-10)
            for mode in E:
                p,_=fit_probs(A,B,weeks,(d['lang'][keep]=='zh').astype(int),tags[ix],w,~val,val,m,mode)
                E[mode][val]=p
                if m==25:np.testing.assert_allclose(p,np.load(tfile)['e_'+mode],atol=1e-8)
        V=mw(U)
        result=dict(models=[names[t] for t in pool],prompts=n,votes=len(ix),pairs=len(pairs),min_pair=int(pairs.min()),policies={})
        for j,key in enumerate(policies):
            p=pi[:,j];diff=p!=pi[:,0]
            direct=diff[g]&(((A==p[g])&(B==pi[g,0]))|((B==p[g])&(A==pi[g,0])))
            result['policies'][key]=dict(switch=int(diff.sum()),direct=int(direct.sum()),wins=int((direct&(np.where(A==p[g],y[ix],1-y[ix])==1)).sum()),choices={names[pool[t]]:int((p==t).sum()) for t in np.unique(p)},fold_choices=[names[pool[t]] for t in pi[[np.where(folds==k)[0][0] for k in range(5)],0]])
        for mode,e in E.items():
            R=np.arange(len(ix))
            I=np.zeros((n,m));D=avg(V,g);T=np.zeros_like(I)
            for c,other,win in [(A,B,y[ix]),(B,A,1-y[ix])]:
                wt=w/e/(m-1)
                np.add.at(I,(g,c),wt*win)
                np.add.at(T,(g,c),wt)
                np.add.at(D,(g,c),wt*(win-expit(U[R,c]-U[R,other])))
            ips,dr,weights=[np.take_along_axis(q,pi,axis=1) for q in (I,D,T)]
            diff=np.c_[ips[:,1:]-ips[:,[0]],dr[:,1:]-dr[:,[0]]]
            ci=bootstrap(diff,folds) if mode=='context' else None
            result[mode]={}
            for j,key in enumerate(policies):
                z=dict(ips=ips[:,j].mean(),dr=dr[:,j].mean(),snips=ips[:,j].sum()/weights[:,j].sum(),ess=weights[:,j].sum()**2/(weights[:,j]@weights[:,j]),matched=int((weights[:,j]>0).sum()))
                if j and ci is not None:
                    z.update(ips_ci=ci[j-1].tolist(),dr_ci=ci[j+1].tolist(),fold_dr=[diff[folds==k,j+1].mean() for k in range(5)])
                    assert (diff[pi[:,j]==pi[:,0],j+1]==0).all()
                result[mode][key]=z
            if mode=='context':
                np.savez_compressed(out/f'paired_{m}.npz',ips=ips,dr=dr,weight=weights,fold=folds,choice=pi)
                print(result['policies'],result['context'],flush=True)
        (out/f'results_{m}.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':
    with threadpool_limits(1):run()
