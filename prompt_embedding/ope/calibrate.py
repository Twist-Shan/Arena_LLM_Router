"""Reconstruct inner out-of-fold utilities to calibrate prices without outer prompts."""
from crossfit import *
def fit(d,k):
    folds=d[7]
    tr=(folds>=0)&(folds!=k)
    d2=list(d)
    d2[7]=np.where(tr,folds,-1)
    with np.load(f.path(k)) as cache:
        need=np.zeros((len(folds),10))
        need[cache['index']]=cache['values']
    with np.load(OUT/f'outer_{k}.npz') as params:
        sig=str(params['signature'])
        for j in range(5):
            if j==k:continue
            dst=OUT/f'inner_utility_{k}_{j}.npz'
            if dst.exists():
                with np.load(dst) as old:assert str(old['signature'])==sig
                continue
            p=base.build(d2,need,j)
            ix=p['ix']
            assert np.all(tr[ix]) and np.all(folds[ix]==j)
            with np.load(OUT/f'inner_{k}_{j}.npz') as fold:
                assert str(fold['signature'])==sig
                np.testing.assert_allclose(fold['u'],p['current'],atol=1e-9,rtol=0)
                raw=need[ix]
                x=np.c_[np.ones(len(raw)),(raw-params['mu'])/params['sd']]
                scale=2*expit(x@params['scalar'])
                gates=2*expit(x@params['W'])
                U=utilities(d,ix,p)
                adjusted=scale[:,None]*(U+(raw*(gates-1))@fold['coef'].T)
                np.savez_compressed(dst,index=ix,score=adjusted,signature=sig)
            print('Saved calibration outputs',k,j,flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        d,*_=source()
        for k in range(5):fit(d,k)
