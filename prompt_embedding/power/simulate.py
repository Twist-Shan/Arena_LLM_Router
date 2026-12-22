"""Monte Carlo with common random numbers and exact paired quota bootstrap weights."""
import os,time,site,sys,csv
from truth import Design, OUT, M, N, SEED_SIM, REQUESTED, GRID, MODES, np, threadpool_limits
if site.getusersitepackages() not in sys.path:sys.path.append(site.getusersitepackages())
import torch
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
BATCH=1000 if DEVICE=='cuda' else 200
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False

def tensor(x,dtype=None):
    return torch.as_tensor(x,dtype=dtype,device=DEVICE)
def simulate(cap,mode,nrun,levels,exact,*,panel=None,destination=OUT):
    start=time.monotonic()
    rng=np.random.default_rng(np.random.SeedSequence([SEED_SIM,cap]))
    x=Design(cap) if panel is None else panel
    shape=(len(levels),nrun,2,3)
    estimates=np.empty(shape,dtype=np.float64)
    probs=tensor(np.stack([x.probabilities(exact[(cap,t)]) for t in levels]))
    count=tensor(x.actual if mode=='replay' else x.e)
    cdf=count.cumsum(1).contiguous()
    norm=tensor(x.weight[:,None]/((M-1)*(x.pooled if mode=='pooled' else x.e)))
    ca=tensor(x.ca);cb=tensor(x.cb)
    plain=tensor(x.r)
    # First compute sums over all retained votes, then collapse duplicate prompts.
    first=np.unique(x.g,return_index=True)[1]
    other=np.setdiff1d(np.arange(x.n),first)
    repeats=[tensor(a) for a in [first,other]]
    dup=tensor(x.g[other])
    # Store the linear map from per-prompt gains to all bootstrap estimates.
    B=tensor(np.vstack((x.delta,x.B)).astype(np.float32)*(100/N))
    direct=tensor(x.group_direct,torch.float32)
    qs=tensor([.025,.975],torch.float32)
    nevents=0
    for startrow in range(0,nrun,BATCH):
        stop=min(startrow+BATCH,nrun)
        size=stop-startrow
        # There are 300 pairs, but 253 give exact zero IPS/DR residual for the policy gap.
        u=tensor(rng.random((x.n,size)))
        edges=torch.searchsorted(cdf,u,right=True)
        r,col=torch.where(edges<cdf.shape[1])
        j=edges[r,col]
        nevents+=len(r)
        y=tensor(rng.random(len(r)))
        w=norm[r,j]
        residual=w*(ca[j]-cb[j])
        b0=w*cb[j]
        b1=-residual*plain[r,j]
        pos=r*size+col
        votes=torch.empty((2,x.n,size),dtype=torch.float32,device=DEVICE)
        for l,t in enumerate(levels):
            shift=residual*(y<probs[l,r,j])
            votes.zero_()
            votes[0].view(-1)[pos]=(b0+shift).float()
            votes[1].view(-1)[pos]=(b1+shift).float()
            p=votes[:,repeats[0],:].contiguous()
            # Multiple votes can share a prompt. Add them in a fixed order.
            if len(other):
                p.index_add_(1,dup,votes[:,repeats[1],:])
            p[1]+=direct[:,None]
            sims=B@p
            ci=torch.quantile(sims[:,1:,:],qs,dim=1)
            estimates[l,startrow:stop]=torch.cat((sims[:,:1,:].transpose(0,1),ci),dim=0).permute(2,1,0).cpu().numpy()
            if l==0 and startrow==0:
                # Cross-check float32 matrix multiplication and quantiles against float64.
                v=p[:,:,:3].cpu().numpy().astype(float)
                ref=np.vstack((x.delta,x.B))@v*(100/N)
                summary=np.concatenate([ref[:,:1,:].transpose(1,0,2),np.quantile(ref[:,1:,:],[.025,.975],axis=1)])
                np.testing.assert_allclose(estimates[l,:3],summary.transpose(2,1,0),atol=2e-5,rtol=0)
        if startrow==0 or stop==nrun or stop%3000==0:
            print('cap',cap,mode,stop,'of',nrun,round(time.monotonic()-start,1),'seconds',flush=True)
    assert np.isfinite(estimates).all()
    np.savez_compressed(destination/f'draws_{cap}_{mode}.npz',draws=estimates,targets=levels,cap=cap,scenario=mode,
        seed=SEED_SIM,boot=len(x.B),mean_retained_votes=nevents/nrun,device=DEVICE)
    for i,t in enumerate(levels):
        if t in REQUESTED:
            v,lo,hi=estimates[i].transpose(2,0,1)
            print(t,'mean',v.mean(0).round(3),'coverage',((lo<=t)&(hi>=t)).mean(0).round(4),
                  'positive',(lo>0).mean(0).round(4),flush=True)
def main():
    print('Simulation on',DEVICE,flush=True)
    with (OUT/'exact.csv').open() as f:
        exact={(int(r['cap']),float(r['target'])):float(r['coefficient']) for r in csv.DictReader(f)}
    jobs=[(5,'context',10000,GRID),(5,'replay',5000,REQUESTED),(5,'pooled',5000,REQUESTED),
          (1,'context',5000,REQUESTED),(10,'context',5000,REQUESTED)]
    for cap,mode,n,levels in jobs:
        simulate(cap,mode,n,levels,exact)
        if DEVICE=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.inference_mode(),threadpool_limits(4):
        main()
