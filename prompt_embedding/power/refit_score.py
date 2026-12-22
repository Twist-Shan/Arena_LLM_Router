"""Evaluate five-fold re-estimated pair propensities, reusing the fixed outcome and router."""
from refit import REPS
from truth import Design, GRID, OUT, N,M,I,J,np,threadpool_limits
from simulate import tensor,torch,DEVICE
import csv
def main():
    x=Design(5)
    pair=[];prop=[]
    for start in range(0,REPS,100):
        with np.load(OUT/f'refit_{start}.npz') as f:
            pair.append(f['pair']);prop.append(f['propensity'])
    pair=np.concatenate(pair);prop=np.concatenate(prop)
    lookup=np.full(len(I),-1,dtype=int)
    lookup[x.keep]=np.arange(len(x.keep))
    ix=lookup[pair]
    s,r=np.nonzero(ix>=0)
    j=ix[s,r]
    c=x.weight[r]/((M-1)*prop[s,r])
    y=np.random.default_rng(4919).random(len(s))
    B=tensor(np.vstack((x.delta,x.B)).astype(np.float32)*(100/N))
    qs=tensor([.025,.975],torch.float32)
    results=[]
    obs=N*s+x.g[r]
    with (OUT/'exact.csv').open() as f:
        coefs={float(d['target']):float(d['coefficient']) for d in csv.DictReader(f) if d['cap']=='5'}
    for t in GRID:
        y1=(y<x.probabilities(coefs[t])[r,j])
        vals=np.stack([np.bincount(obs,weights=c*v,minlength=REPS*N).reshape(REPS,N)
            for v in (x.ca[j]*y1+x.cb[j]*(1-y1),x.slope[j]*(y1-x.r[r,j]))])
        vals[1]+=x.group_direct
        boot=B@tensor(vals,torch.float32).transpose(1,2)
        ci=torch.quantile(boot[:,1:,:],qs,dim=1)
        point=(vals@x.delta).T*(100/N)
        summary=np.concatenate([point[:,:,None],ci.permute(2,1,0).cpu().numpy()],axis=2)
        check=x.B@vals[:,:3,:].transpose(0,2,1)*(100/N)
        np.testing.assert_allclose(summary[:3,:,1:],np.quantile(check,[.025,.975],axis=1).transpose(2,1,0),
                                   rtol=0,atol=2.e-5)
        results.append(summary)
    np.savez_compressed(OUT/'draws_5_refit.npz',draws=np.stack(results),targets=GRID,cap=5,scenario='refit',
        seed=4919,boot=len(x.B),mean_retained_votes=len(r)/REPS,device=DEVICE)
if __name__=='__main__':
    with torch.inference_mode(),threadpool_limits(1):main()
