"""Five-fold conditional Bradley-Terry fits. The only experimental variable is the prompt input."""
from pathlib import Path
import sys,csv,time
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'objectives'))
from data import SRC,PREV,batches,GRID,REPORT,cf,NAMES,meanwin,average,quotas,assign,pseudo,DRAWS,SEED
OUT=ROOT/'local/representations'
METHODS=('random','ten','semantic','concat','prefix','concat_prefix','concat_scaled')
PRIMARY=METHODS[:4]
EST=('ips','dr')
def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def standardize(z,tr,ten):
    mu=z[tr].mean(axis=0)
    scale=z[tr].std(0) if ten else np.sqrt(z[tr].var(0).sum()/10)
    x=(z-mu)/scale
    np.testing.assert_allclose(x[tr].var(0).sum(),10.,atol=1e-10)
    return x,mu,scale

def train():
    raw,stamp,names=cf.source()
    ix=np.flatnonzero(raw[7]>=0)
    ids,a,b,y,pre,F=[raw[j][ix] for j in [0,1,2,3,5,7]]
    pool=np.array([names.index(k) for k in NAMES])
    with np.load(SRC/'design.npz') as p:
        np.testing.assert_array_equal(p['ids'],ids)
        take=(p['t']>='2025-05-29')&np.isin(a,pool)&np.isin(b,pool)
    uid,g=np.unique(ids[take],return_inverse=True)
    assert len(uid)==9200 and take.sum()==9362 and len(ids)==31456
    path=OUT/'semantic.npz'
    digest=cf.sha(path)
    with np.load(path) as p:
        keys=p['keys'].astype(str)
        assert set(keys)==set(ids)
        pos=np.searchsorted(keys,ids)
        np.testing.assert_array_equal(keys[pos],ids)
        semantic=p['vectors'][pos].astype(float)
        long=p['tokens'][pos]>128
    np.testing.assert_array_equal(semantic[~long],pre[~long])
    assert pre.shape==semantic.shape==(31456,384)
    print('Long prompts among evaluated',len(set(ids[take&long])),flush=True)
    print('Training five OOF splits',flush=True)
    loss=np.full((len(ids),len(METHODS)-1),np.nan)
    logs=[]
    for k,d,ref in batches():
        tr=F!=k
        test=~tr
        val=test&take
        assert set(ids[tr]).isdisjoint(ids[test])
        group,vg=np.unique(g[test[take]],return_inverse=True)
        np.testing.assert_array_equal(d['group_ids'],group)
        np.testing.assert_array_equal(d['g'],vg)
        np.testing.assert_array_equal(d['y'],y[val])
        for i,x in enumerate((a,b)):np.testing.assert_array_equal(pool[d['ab'[i]]],x[val])
        with np.load(cf.f.path(k)) as p:
            assert str(p['stamp'])==stamp and set(ids[tr])==set(raw[0][p['take']])
            np.testing.assert_array_equal(p['index'],ix)
            Z=p['values']
        blocks={};save={}
        for tag,v in (('ten',Z),('semantic',semantic),('prefix',pre)):
            x,mu,scale=standardize(v,tr,tag=='ten')
            blocks[tag]=x
            save[tag+'_mu']=mu
            save[tag+'_scale']=scale
        def design(method):
            if method in blocks:return blocks[method]
            text=blocks['prefix' if method=='concat_prefix' else 'semantic']
            return np.c_[blocks['ten'],text]/(np.sqrt(2.) if method=='concat_scaled' else 1.)
        predicted=[]
        for j,m in enumerate(METHODS[1:]):
            start=time.time()
            x=design(m)
            T,diag,width=cf.base.fit.design(('features',),{'features':x},a,b,tr)
            reg=np.tile(np.r_[1.,np.full(width-1,500.)],len(names))
            beta=cf.base.fit.ridge(T,diag,reg,y[tr],np.zeros(len(reg))).reshape(-1,width)
            del T
            save['coef_'+m]=beta
            U=np.c_[np.ones(test.sum()),x[test]]@beta.T
            ra=np.arange(len(U))
            logit=U[ra,a[test]]-U[ra,b[test]]
            loss[test,j]=np.logaddexp(0.,logit)-logit*y[test]
            u=U[take[test]][:,pool]
            grouped=average(u,vg)
            np.testing.assert_allclose(grouped[vg],u,rtol=0,atol=1e-11)
            pred=meanwin(grouped)
            if m=='ten':
                np.testing.assert_allclose(pred,ref[0],atol=1e-11,rtol=0)
                with np.load(PREV/f'ten_{k}.npz') as p:
                    np.testing.assert_allclose(beta,p['beta'],atol=1e-11,rtol=0)
            predicted.append(pred)
            logs.append(dict(fold=k,method=m,dimensions=width-1,train_votes=tr.sum(),
                holdout_votes=test.sum(),overlap_votes=val.sum(),overlap_prompts=len(group),
                total_variance=x[tr].var(0).sum(),logloss=loss[test,j].mean(),
                overlap_logloss=loss[val,j].mean()))
            print(k,m,round(logs[-1]['logloss'],6),round(time.time()-start,1),'s',flush=True)
        np.savez_compressed(OUT/f'fit_{k}.npz',**save,score=np.stack(predicted),source=cf.sha(SRC/f'fold_{k}.npz'),
            digest=digest,group=group,methods=METHODS[1:],train_ids=np.unique(ids[tr]).astype('S64'),
            held_ids=np.unique(ids[test]).astype('S64'))
    assert np.isfinite(loss).all()
    np.savez_compressed(OUT/'loss.npz',loss=loss,fold=F,take=take,long=long,groups=np.unique(ids,return_inverse=True)[1])
    table('fits',logs)
    for j,m in enumerate(METHODS[1:]):
        print(m,loss[:,j].mean(),loss[take,j].mean(),flush=True)

def records():
    digest=cf.sha(OUT/'semantic.npz')
    for k,d,ref in batches():
        with np.load(OUT/f'fit_{k}.npz') as p:
            assert str(p['source'])==cf.sha(SRC/f'fold_{k}.npz') and str(p['digest'])==digest
            np.testing.assert_array_equal(p['group'],d['group_ids'])
            np.testing.assert_array_equal(p['methods'],METHODS[1:])
            s=p['score']
            np.testing.assert_allclose(s[0],ref[0],rtol=0,atol=1e-11)
        lo=np.full(len(GRID),-1,dtype=int);hi=lo.copy()
        share=np.empty(len(GRID))
        for (a,b),pairs in quotas(d,GRID).items():
            for h,q in pairs:
                lo[h],hi[h],share[h]=a,b,q
        assert np.all(lo>=0)
        scores=(s[:,:,hi]-s[:,:,lo]).transpose(2,0,1)
        yield k,d,scores,lo,hi,share

if __name__=='__main__':
    with threadpool_limits(1):train()
