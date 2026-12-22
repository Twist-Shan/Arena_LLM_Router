"""Prompt-blocked five-fold router. Refit the calibration entirely inside each outer fold."""
from pathlib import Path
import sys, json, time, hashlib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'local'/'ope'
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'axis_scale'))
import train as axis
from train import f,base
from prepare import DEFAULT

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source():
    d,_,_,stamp=f.source()
    names=f.e.read(ROOT/'local/logloss_pilot/model_index.json')['models']
    assert len(names)==52 and sorted(names)==names
    assert len(set(zip(d[0][d[7]>=0],d[7][d[7]>=0])))==29951
    return d,stamp,names

def utilities(d,ix,p):
    std=[(z[ix]-p[s+'_mean'])/p[s+'_scale'] for z,s in zip(d[4:7],('tags','text','shape'))]
    v=np.clip(np.c_[std[0],std[2]],-3.,3.)
    i,j=np.triu_indices(v.shape[1])
    phi=np.c_[(v-p['linear_mean'])/p['linear_scale'],
              (v[:,i]*v[:,j]-p['poly_mean'])/p['poly_scale'],std[1]]
    z=np.column_stack([np.ones(len(ix)),*std,(p['need']-p['need_mean'])/p['need_scale']])
    u=z@p['current_coef'].T+np.outer(phi@p['gate'],p['strength'])
    rows=np.arange(len(ix))
    np.testing.assert_allclose(u[rows,d[1][ix]]-u[rows,d[2][ix]],p['current'],atol=1e-9,rtol=0)
    return u

def one(d,stamp,k):
    start=time.time()
    ids,a,b,y=d[:4]
    folds=d[7]
    tr,va=base.masks(folds,k)
    assert set(ids[tr]).isdisjoint(ids[va])
    src=f.path(k)
    with np.load(src) as cache:
        assert str(cache['stamp'])==stamp
        need=np.zeros((len(y),10))
        need[cache['index']]=cache['values']
        assert set(ids[cache['take']])==set(ids[tr])
    ix,raw,logit,h,coef=axis.parts(d,k)
    assert np.array_equal(ix,np.flatnonzero(va))
    np.testing.assert_array_equal(need[ix],raw)
    with np.load(base.file(k)) as p:
        U=utilities(d,ix,p)
        strength=p['strength']
        simple=np.column_stack([np.ones(len(ix)),*[(z[ix]-p[s+'_mean'])/p[s+'_scale']
                      for z,s in zip(d[4:7],('tags','text','shape'))],
                      (p['need']-p['need_mean'])/p['need_scale']])@p['plain_coef'].T
        np.testing.assert_allclose(simple[np.arange(len(ix)),a[ix]]-simple[np.arange(len(ix)),b[ix]],p['plain'],atol=1e-9)
    sig=sha(src)+sha(base.file(k))+sha(Path(axis.__file__))+sha(Path(__file__))
    # Freeze this outer split's prompt-only KRR. Its training predictions are leave-one-prompt-out.
    # Inner fits use no vote from the calibration fold or outer fold.
    f2=folds.copy()
    f2[~tr]=-1
    d2=list(d)
    d2[7]=f2
    u=np.full(len(y),np.nan)
    contrib=np.full_like(need,np.nan)
    for j in range(5):
        if j==k:continue
        take=np.flatnonzero(f2==j)
        assert np.all(tr[take]) and not set(ids[take])&set(ids[(f2>=0)&(f2!=j)])
        file=OUT/f'inner_{k}_{j}.npz'
        if not file.exists():
            inner=base.build(d2,need,j)
            base.verify(d2,j,inner)
            np.savez_compressed(file,signature=sig,index=inner['ix'],u=inner['current'],
                coef=inner['current_coef'][:,-10:]/inner['need_scale'])
            print('outer',k,'inner',j,'time',round(time.time()-start,1),flush=True)
        with np.load(file) as inner:
            assert str(inner['signature'])==sig
            np.testing.assert_array_equal(take,inner['index'])
            u[take]=inner['u']
            w=inner['coef']
            contrib[take]=need[take]*(w[a[take]]-w[b[take]])
    assert np.array_equal(np.isfinite(u),tr) and np.isfinite(contrib[tr]).all()
    x,s,mu,sd,scalar=axis.inputs(need[tr],u[tr],y[tr],np.ones(tr.sum(),bool))
    W=axis.solve('diagonal',x,u[tr],contrib[tr],y[tr],s,10)
    z=np.c_[np.ones(len(ix)),(raw-mu)/sd]
    scale=2*expit(z@scalar)
    pred,gates=axis.predict(W,z,logit,h,scale)
    calibrated=scale[:,None]*(U+(raw*(gates-1))@coef.T)
    r=np.arange(len(ix))
    np.testing.assert_allclose(calibrated[r,a[ix]]-calibrated[r,b[ix]],pred,atol=1e-9,rtol=0)
    np.savez_compressed(OUT/f'outer_{k}.npz',index=ix,signature=sig,logits=calibrated,
                     strength=strength,plain=simple,raw=U,mu=mu,sd=sd,scalar=scalar,W=W)
    print('fold',k,len(ix),round(time.time()-start,1),'seconds',flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        d,stamp,names=source()
        for k in range(5):one(d,stamp,k)
