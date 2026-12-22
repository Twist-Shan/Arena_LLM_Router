"""Predictable batched importance sampling. The simulator alone has the Bernoulli truth."""
import sys,time,site
from basis import (Frame,OUT,SEED,ROUNDS,PRIOR,EXPLORE,REPS,GROUPS,K,REQUESTED,
                   METHODS,RULES,np,threadpool_limits)
if site.getusersitepackages() not in sys.path:sys.path.append(site.getusersitepackages())
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
SIZE=500
def gpu(x,dtype=None):return torch.as_tensor(x,dtype=dtype,device=DEVICE)
def run_arm(f,t,method,rule,reps=REPS,seed=SEED,prefix_name='',sample_for=None):
    """Batch and fold sample sizes are fixed. Neither estimates nor CIs use the true risks."""
    start=time.monotonic()
    p=f.probabilities(t)
    optimize=method if sample_for is None else sample_for
    prior=f.policy(optimize,rule,p if rule=='oracle' else None)
    q=prior.ravel()
    cell=f.bin
    mass_np=np.bincount(cell,q).reshape(K,GROUPS)
    mass=gpu(mass_np)
    prefix=gpu(np.cumsum(mass_np.ravel())-mass_np.ravel())
    # Within each cell sample from the known reference allocation, independent of feedback.
    cdf=np.cumsum(q[f.order],dtype=np.float64)
    cdf[-1]=K
    cdf=gpu(cdf)
    a,b=f.g(method)
    def in_order(z):return gpu(z.ravel()[f.order])
    yprob=in_order(p)
    score1=in_order(f.c*a/prior)
    score0=in_order(f.c*b/prior)
    if rule=='adaptive':
        h0=f.second(optimize,f.m)
        design_a,design_b=f.g(optimize)
        ratio1=in_order(design_a*design_a/h0)
        ratio0=in_order(design_b*design_b/h0)
    # Conditional variance for diagnostics, walled off from the sampling and SE calculation.
    mu,num=f.moments(method,p)
    diag=gpu(np.bincount(cell,(num/prior).ravel()).reshape(K,GROUPS))
    mean_sq=gpu(mu**2)
    rng=np.random.default_rng(seed)
    total_count=gpu(f.counts)
    plugin=f.x.ref_gain if method=='dr' else 0.
    runs=np.empty((reps,3+ROUNDS))
    trace=[]
    for begin in range(0,reps,SIZE):
        end=min(begin+SIZE,reps)
        n=end-begin
        accum=torch.zeros((n,3+ROUNDS),device=DEVICE,dtype=torch.float64)
        sums=torch.zeros((n,K*GROUPS),device=DEVICE,dtype=torch.float64)
        counts=torch.zeros_like(sums)
        accum[:,0]=plugin
        for step,ns in enumerate(f.batch_counts):
            # Only previous batches enter the current probabilities.
            if rule=='adaptive' and step:
                multiplier=torch.sqrt((sums+PRIOR)/(counts+PRIOR)).view(n,K,GROUPS)
                factor=EXPLORE+(1-EXPLORE)*multiplier/(multiplier*mass).sum(2,keepdim=True)
            else:
                factor=torch.ones((n,K,GROUPS),device=DEVICE,dtype=torch.float64)
            # Quantities below are independent of the event drawn in the current round.
            prior_var=(diag/factor).sum(2)-mean_sq
            vv=(prior_var*gpu(ns)/total_count.square()).sum(1)
            accum[:,2]+=vv
            accum[:,3+step]=vv
            if begin==0:trace.append(factor[0].cpu().numpy())
            folds=gpu(np.repeat(np.arange(K),ns))
            # One random number for the allocation and a separate one for the response.
            U=gpu(rng.random((n,len(folds))))+folds
            V=gpu(rng.random((n,len(folds))))
            if rule=='adaptive' and step:
                cprob=(factor*mass).reshape(n,-1)
                cs=cprob.cumsum(1)
                cs[:,-1]=K
                g=torch.searchsorted(cs,U,right=True)
                mult=factor.reshape(n,-1).gather(1,g)
                z=prefix[g]+(U-(cs-cprob).gather(1,g))/mult
                pos=torch.searchsorted(cdf,z,right=True)
            else:
                pos=torch.searchsorted(cdf,U,right=True)
                if rule=='adaptive':
                    g=torch.searchsorted(gpu(np.cumsum(mass_np.ravel())),U,right=True)
                mult=1.
            win=V<yprob[pos]
            value=torch.where(win,score1[pos],score0[pos])/mult
            if rule=='adaptive':
                response=torch.where(win,ratio1[pos],ratio0[pos])
                sums.scatter_add_(1,g,response)
                counts.scatter_add_(1,g,torch.ones_like(response))
            # Variance estimate uses only within-wave variation; independent of diag.
            for k,v in enumerate(value.split(ns.tolist(),dim=1)):
                sv,avg=torch.var_mean(v,dim=1,correction=1)
                accum[:,0]+=avg*(ns[k]/f.counts[k])
                accum[:,1]+=sv*(ns[k]/f.counts[k]**2)
        runs[begin:end]=accum.cpu().numpy()
    assert np.isfinite(runs).all() and np.min(runs[:,1:])>0
    path=OUT/f'{prefix_name}{rule}_{method}_{t:g}.npz'
    np.savez_compressed(path,sample=runs,trace=np.stack(trace),target=t,method=method,rule=rule,reps=reps,
                      sizes=f.batch_counts,seed=seed,prior=PRIOR,explore=EXPLORE,device=DEVICE,sample_for=optimize)
    point=runs[:,0];se=np.sqrt(runs[:,1])
    print(t,method,rule,'mean',round(point.mean(),5),'var',round(runs[:,2].mean(),7),
        'power',round((abs(point)>1.95996398454*se).mean(),5),round(time.monotonic()-start,2),'s',flush=True)
def main():
    f=Frame()
    print('Device',DEVICE,'round sizes',f.batch_counts.sum(1),flush=True)
    for t in [1.,0.,.5,2.,3.,5.]:
        for method in METHODS:
            for rule in RULES:
                run_arm(f,t,method,rule)
if __name__=='__main__':
    with threadpool_limits(1),torch.inference_mode():main()
