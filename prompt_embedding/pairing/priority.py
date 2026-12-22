"""Independent preference draws within each fold. HT / DR for the original frozen finite frame."""
import time
from pair_design import Trial,OUT,CAP,RUNS,BOOT_SEED,DRAW_SEED,M,N,np,levels,coefficients,threadpool_limits
from simulate import tensor,torch,DEVICE
BATCH=500 if DEVICE=='cuda' else 200
BOOT=3000

def bootstrap_weights(strata):
    # Each observed draw is one independent sampling unit, regardless of repeated prompt indices.
    rng=np.random.default_rng(BOOT_SEED)
    W=np.empty((BOOT+1,sum(map(len,strata))),dtype=np.float32)
    W[0]=1.
    for ix in strata:
        n=len(ix)
        for i in range(0,BOOT,100):
            draw=rng.integers(n,size=(100,n))
            w=np.bincount((draw+np.arange(100)[:,None]*n).ravel(),minlength=n*100).reshape(100,n)
            assert (w.sum(1)==n).all()
            W[i+1:i+101,ix]=w
    return W

def resample(x):
    start=time.monotonic()
    mode=x.mode
    assert x.resample and mode in ('disagreement','iid_candidate')
    W=bootstrap_weights(x.strata)
    B=tensor(W)
    policy=levels(mode)
    truth=coefficients()
    probs=tensor(np.stack([x.probabilities(truth[(CAP,t)]) for t in policy]))
    # For fold k, p(i) is conditional on k, and n_k counts independent draws in k.
    # c includes 100/N, the original within-prompt averaging and the policy contrast.
    coef=tensor(x.c/x.hits)
    e=tensor(x.e[0])
    np.testing.assert_array_equal(x.e,np.broadcast_to(x.e[0],x.e.shape))
    reg=tensor(x.r)
    a=tensor(x.ca);b=tensor(x.cb)
    choices=tensor(np.repeat(np.arange(len(a)),np.abs(x.slope).astype(int)))
    assert len(choices)==2*(M-1)
    qs=tensor([.025,.975],torch.float32)
    cdf=np.empty(x.n)
    for k,ix in enumerate(x.strata):
        cdf[ix]=k+np.cumsum(x.rho[ix]);cdf[ix[-1]]=k+1
    assert np.diff(cdf).min()>0
    cdf=tensor(cdf)
    starts=tensor(x.fold[:,None])
    rng=np.random.default_rng(DRAW_SEED)
    summary=np.empty((len(policy),RUNS,2,3),float)
    freq=np.zeros(x.n)
    head=0
    for l in range(0,RUNS,BATCH):
        r=min(l+BATCH,RUNS)
        size=(x.n,r-l)
        ix=torch.searchsorted(cdf,tensor(rng.random(size))+starts,right=True)
        j=choices[tensor(rng.integers(len(choices),size=size))]
        u=tensor(rng.random(size))
        head+=int((torch.abs(a[j]-b[j])==2).sum())
        freq+=np.bincount(ix.cpu().numpy().ravel(),minlength=x.n)
        scale=coef[ix]/((M-1)*e[j])
        base=scale*b[j]
        diff=scale*(a[j]-b[j])
        # The IPS to DR correction does not depend on the generated vote.
        correction=-diff*reg[ix,j]-base
        adjustment=B@correction.float()+x.ref_gain
        for h,t in enumerate(policy):
            values=base+diff*(u<probs[h,ix,j])
            ips=B@values.float()
            samples=torch.stack([ips,ips+adjustment])
            ci=torch.quantile(samples[:,1:,:],qs,dim=1)
            result=torch.cat((samples[:,:1,:].transpose(0,1),ci),dim=0).permute(2,1,0).cpu().numpy()
            summary[h,l:r]=result
            if l==0 and t in (0,1,5):
                raw=W@values[:,:3].cpu().numpy()
                dr=W@(values[:,:3]+correction[:,:3]).cpu().numpy()+x.ref_gain
                ref=np.stack((raw,dr),axis=1)
                expected=np.concatenate((ref[:1],np.quantile(ref[1:],[.025,.975],axis=0)))
                np.testing.assert_allclose(result[:3],expected.transpose(2,1,0),atol=3e-5,rtol=0)
        if l==0 or r%2500==0:print(mode,r,round(time.monotonic()-start,1),'seconds',flush=True)
    assert freq.sum()==RUNS*x.n and np.isfinite(summary).all()
    assert abs(head/RUNS-x.n/24)<2
    np.savez_compressed(OUT/f'draws_{CAP}_{mode}.npz',draws=summary,targets=policy,cap=CAP,scenario=mode,
        seed=DRAW_SEED,boot_seed=BOOT_SEED,boot=BOOT,mean_retained_votes=x.n,device=DEVICE,
        mean_head=head/RUNS,mean_counts=freq/RUNS)
    for h,t in enumerate(policy):
        if t not in (0,.5,1.,2.,3.,5.):continue
        v,lo,hi=summary[h].transpose(2,0,1)
        print(mode,t,'mean',v.mean(0).round(4),'var',v.var(0).round(4),'power',
            ((lo>0)|(hi<0)).mean(0).round(4),flush=True)

if __name__=='__main__':
    with torch.inference_mode(),threadpool_limits(4):
        for name in ['disagreement','iid_candidate']:
            resample(Trial(name))
            if DEVICE=='cuda':torch.cuda.empty_cache()
