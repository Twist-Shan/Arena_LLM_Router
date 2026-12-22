"""Stress-test finite-sample error by refitting the original match model in each synthetic dataset."""
import os
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ope'))
from nuisance import fit_probs
OUT=ROOT/'local/power'
REPS=800
def init():
    global arr, cdf, i, j
    with np.load(OUT/'panel.npz') as p:
        arr={k:p[k] for k in ['fold','weight','week','zh','tags']}
        cdf=p['e'].cumsum(1)
    i,j=np.triu_indices(25,1)
    cdf[:,-1]=1.
    cdf+=np.arange(len(cdf))[:,None]
def fit(index):
    z=arr
    rng=np.random.default_rng(np.random.SeedSequence([8741,index]))
    pair=np.searchsorted(cdf.ravel(),np.arange(len(cdf))+rng.random(len(cdf)))%len(i)
    prop=np.empty(len(cdf))
    for k in range(5):
        va=z['fold']==k
        prop[va],_=fit_probs(i[pair],j[pair],z['week'],z['zh'],z['tags'],z['weight'],~va,va,25)
    assert np.all((prop>0)&(prop<1))
    return pair.astype(np.int16),prop

if __name__=='__main__':
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
        for start in range(0,REPS,100):
            path=OUT/f'refit_{start}.npz'
            if path.exists():
                with np.load(path) as p:assert p['pair'].shape==(100,9362)
                continue
            a,b=zip(*pool.map(fit,range(start,start+100)))
            np.savez(path,pair=np.stack(a),propensity=np.stack(b))
            print(start+100,'of',REPS,'elapsed',round(time.monotonic()-t,2),flush=True)
