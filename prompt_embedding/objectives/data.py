"""Construct training-only DR rewards inside each existing outer split."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'assignment'))
from evaluate import batches,quotas,assign,ranks,EST,REPORT,SEED,DRAWS,pseudo
from embedding import SRC,OUT as PREV,cf,meanwin,average
from nuisance import fit_probs
OUT=ROOT/'local/objectives'
OUT.mkdir(exist_ok=True,parents=True)
NAMES=json.loads((SRC/'cohort.json').read_text())['models']
with np.load(PREV/'contributions.npz') as old:
    GRID=old['grid']
assert len(GRID)==214

def table(file,rows):
    with (OUT/(file+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def bt(Z,a,b,y,mask,m):
    mu=Z[mask].mean(0)
    sd=Z[mask].std(0)
    assert sd.min()>1e-8 and len(set(np.r_[a[mask],b[mask]]))==m
    X,diag,width=cf.base.fit.design(('need',),{'need':(Z-mu)/sd},a,b,mask)
    reg=np.tile(np.r_[1.,np.full(10,500.)],m)
    beta=cf.base.fit.ridge(X,diag,reg,y[mask],np.zeros(len(reg))).reshape(m,width)
    return beta,mu,sd

def apply(Z,model):
    coef,mu,sd=model
    return np.c_[np.ones(len(Z)),(Z-mu)/sd]@coef.T

def build():
    raw,stamp,names=cf.source()
    ix=np.flatnonzero(raw[7]>=0)
    ids,a,b,y,fold=map(lambda v:v[ix],(raw[0],raw[1],raw[2],raw[3],raw[7]))
    model=np.array([names.index(name) for name in NAMES])
    m=len(model)
    lookup=np.full(len(names),-1)
    lookup[model]=np.arange(m)
    with np.load(SRC/'design.npz') as t:
        np.testing.assert_array_equal(t['ids'],ids)
        day=t['t'].astype('datetime64[D]')
        use=(day>=np.datetime64('2025-05-29'))&(lookup[a]>=0)&(lookup[b]>=0)
        zh=(t['lang'][use]=='zh').astype(int)
    week=np.minimum((day[use]-np.datetime64('2025-05-29')).astype(int)//7,7)
    tags=raw[4][ix][use]
    A,B,F=lookup[a[use]],lookup[b[use]],fold[use]
    uid,g,cnt=np.unique(ids[use],return_inverse=True,return_counts=True)
    w=1./cnt[g]
    assert (len(uid),len(A))==(9200,9362)
    assert len(set(zip(uid[g],F)))==len(uid)
    assert np.all((A!=B)&(A>=0)&(B>=0))
    logs=[]
    for k,d,scores in batches():
        train=fold!=k
        tr=F!=k
        va=~tr
        with np.load(cf.f.path(k)) as feat:
            assert str(feat['stamp'])==stamp
            np.testing.assert_array_equal(feat['index'],ix)
            assert set(raw[0][feat['take']])==set(ids[train])
            Z=feat['values']
        assert not set(ids[train])&set(ids[~train])
        train_ids,tg=np.unique(g[tr],return_inverse=True)
        test_ids,vg=np.unique(g[va],return_inverse=True)
        np.testing.assert_array_equal(test_ids,d['group_ids'])
        np.testing.assert_array_equal(vg,d['g'])
        np.testing.assert_array_equal(y[use][va],d['y'])
        for u,v in [(A,'a'),(B,'b')]:np.testing.assert_array_equal(u[va],d[v])
        # Refit exactly the prior log-loss router. No outer validation outcomes enter any fit.
        log=bt(Z,a,b,y,train,len(names))
        trainZ=average(Z[use][tr],tg)
        testZ=average(Z[use][va],vg)
        np.testing.assert_allclose(trainZ[tg],Z[use][tr],atol=1e-10)
        np.testing.assert_allclose(testZ[vg],Z[use][va],atol=1e-10)
        logits=apply(testZ,log)[:,model]
        predicted=meanwin(logits)
        np.testing.assert_allclose(predicted,scores[0],rtol=0,atol=1e-10)
        # Additional log-loss control, common active sample and linear utility differences.
        ctrl=bt(Z[use],A,B,y[use],tr,m)
        linear=apply(testZ,ctrl)
        # For each of the four remaining groups, train a separate reward model and
        # pair propensity without that group or the final outer test fold.
        reward=np.full((len(A),m),np.nan)
        for j in range(5):
            if j==k:continue
            learn=train&(fold!=j)
            inn=tr&(F!=j)
            valid=F==j
            assert set(ids[learn]).isdisjoint(ids[~learn])
            assert not np.any((inn|valid)&va)
            mu=bt(Z,a,b,y,learn,len(names))
            U=apply(Z[use][valid],mu)[:,model]
            e,seen=fit_probs(A,B,week,zh,tags,w,inn,valid,m)
            assert np.isfinite(e).all() and e.min()>0
            ii=np.arange(len(U))
            r=expit(U[ii,A[valid]]-U[ii,B[valid]])
            obs=y[use][valid]
            delta=(obs-r)/((m-1)*e)
            V=meanwin(U)
            V[ii,A[valid]]+=delta
            V[ii,B[valid]]-=delta
            np.testing.assert_allclose(V.mean(axis=1),.5,atol=1e-11)
            reward[valid]=V
            logs.append(dict(outer=k,inner=j,regression_votes=int(learn.sum()),
                propensity_votes=int(inn.sum()),pseudo_label_votes=int(valid.sum()),
                outer_held_votes=int(va.sum()),unseen_pair_rows=int((seen==0).sum()),
                max_inverse_weight=float(np.max(1./((m-1)*e)))))
        assert np.isnan(reward[va]).all() and np.isfinite(reward[tr]).all()
        tau=average(reward[tr],tg)
        center=trainZ.mean(0)
        scale=trainZ.std(0)
        X=(trainZ-center)/scale
        T=(testZ-center)/scale
        np.savez_compressed(OUT/f'inputs_{k}.npz',X=X,T=T,reward=tau,logloss=predicted,
            control=linear,center=center,scale=scale,train_ids=train_ids,test_ids=test_ids,
            fold_digest=cf.sha(SRC/f'fold_{k}.npz'),beta=log[0],mu=log[1],sd=log[2])
        print(k,len(X),len(T),'verified log loss and constructed inner DR targets',flush=True)
    table('splits',logs)

if __name__=='__main__':
    with threadpool_limits(1): build()
