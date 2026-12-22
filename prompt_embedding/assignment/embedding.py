"""Fit a strict ten-dimensional assignment predictor on each outer training split."""
from pathlib import Path
import json,sys
import numpy as np
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'ope'))
import crossfit as cf
from prepare_ope import meanwin,average

SRC=ROOT/'local/ope'
OUT=ROOT/'local/assignment'
OUT.mkdir(exist_ok=True,parents=True)

def fit():
    data,stamp,all_names=cf.source()
    ids,a,b,y=data[:4]
    folds=data[7]
    names=json.loads((SRC/'cohort.json').read_text())['models']
    index=np.array([all_names.index(n) for n in names])
    incl=(folds>=0)
    with np.load(SRC/'design.npz') as design:
        np.testing.assert_array_equal(ids[incl],design['ids'])
        w=design['t']>='2025-05-29'
        sub=np.flatnonzero(incl)[w & np.isin(a[incl],index) & np.isin(b[incl],index)]
    keys,global_group=np.unique(ids[sub],return_inverse=True)
    assert len(sub)==9362 and len(keys)==9200
    seen=[]
    for k in range(5):
        tr=incl&(folds!=k)
        val=sub[folds[sub]==k]
        assert set(ids[tr]).isdisjoint(set(ids[folds==k]))
        with np.load(cf.f.path(k)) as features:
            assert str(features['stamp'])==stamp
            assert set(ids[features['take']])==set(ids[tr])
            z=np.zeros((len(ids),10))
            z[features['index']]=features['values']
        mu=z[tr].mean(0)
        sd=z[tr].std(0)
        assert (sd>1e-6).all()
        normalized=(z-mu)/sd
        # Use the same intercept and ten-dimensional penalties as in the original router.
        X,diag,width=cf.base.fit.design(('need',),{'need':normalized},a,b,tr)
        reg=np.tile(np.r_[1.,np.full(10,500.)],len(all_names))
        beta=cf.base.fit.ridge(X,diag,reg,y[tr],np.zeros(len(reg))).reshape(-1,width)
        group,g=np.unique(global_group[folds[sub]==k],return_inverse=True)
        Z=average(normalized[val],g)
        np.testing.assert_allclose(Z[g],normalized[val],atol=1e-10,rtol=0)
        with np.load(SRC/f'fold_{k}.npz') as old, np.load(SRC/f'outer_{k}.npz') as router:
            assert str(router['signature'])==cf.sha(cf.f.path(k))+cf.sha(cf.base.file(k))+cf.sha(cf.Path(cf.axis.__file__))+cf.sha(cf.Path(cf.__file__))
            np.testing.assert_array_equal(group,old['group_ids'])
            np.testing.assert_array_equal(g,old['g'])
            np.testing.assert_array_equal(index[old['a']],a[val])
            np.testing.assert_array_equal(index[old['b']],b[val])
            np.testing.assert_array_equal(old['y'],y[val])
            pos=np.searchsorted(router['index'],val)
            np.testing.assert_array_equal(router['index'][pos],val)
            check=average(meanwin(router['logits'][pos][:,index]),g)
            np.testing.assert_allclose(old['held'],check,atol=1e-12)
        U=np.c_[np.ones(len(Z)),Z]@beta[index].T
        pred=meanwin(U)
        assert pred.shape==(len(group),25) and np.allclose(pred.mean(axis=1),.5)
        np.savez_compressed(OUT/f'ten_{k}.npz',score=pred,mu=mu,sd=sd,beta=beta,
            group_ids=group,source=cf.sha(SRC/f'fold_{k}.npz'))
        seen.extend(group.tolist())
        print('Fold',k,'train votes',tr.sum(),'evaluated prompts',len(group),flush=True)
    assert sorted(seen)==list(range(9200))

if __name__=='__main__':
    with threadpool_limits(1):fit()
