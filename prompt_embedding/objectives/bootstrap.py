"""Re-sort each paired bootstrap draw and re-enforce every model's quota."""
import numpy as np
import numba as nb
from threadpoolctl import threadpool_limits
from data import DRAWS,SEED,GRID,PREV,OUT,REPORT,ranks,pseudo,table
from evaluate_rules import METHODS,ESTIMATORS,records
from intervals import intervals

@nb.njit(parallel=True)
def select(w,orders,end_tie,starts,limits,targets,cols,base,up,ips,dr):
    """Aggregate both contrasts in one scan per distinct ordering, respecting score ties."""
    result=np.zeros((len(targets),2,len(w)))
    for s in nb.prange(len(starts)):
        first=starts[s]
        limit=limits[s]
        a,b=base[s],up[s]
        for r in range(len(w)):
            used=0
            v0,v1=0.,0.
            goal=first
            for pos in range(orders.shape[1]):
                if goal>=limit:break
                if pos==0 or end_tie[s,pos-1]:
                    count=0
                    t0,t1=0.,0.
                i=orders[s,pos]
                n=w[r,i]
                if n:
                    count+=n
                    t0+=n*(ips[i,b]-ips[i,a])
                    t1+=n*(dr[i,b]-dr[i,a])
                if not end_tie[s,pos] or count==0:continue
                while goal<limit and targets[goal]<=used+count:
                    z=(targets[goal]-used)/count
                    result[cols[goal],0,r]=v0+z*t0
                    result[cols[goal],1,r]=v1+z*t1
                    goal+=1
                used+=count
                v0+=t0
                v1+=t1
    return result

def one_fold(d,scores,low,high,share,rng,methods=METHODS):
    n=len(d['held'])
    z=np.stack(pseudo(d)[:2])
    m=len(methods)
    # Same exact draws as the previous ten-dimensional experiment.
    w=np.zeros((DRAWS+1,n),dtype=np.int16)
    for lo in range(0,len(w),100):
        hi=min(lo+100,len(w))
        draw=rng.integers(n,size=(hi-lo,n))
        w[lo:hi]=np.bincount((draw+np.arange(hi-lo)[:,None]*n).ravel(),minlength=(hi-lo)*n).reshape(-1,n)
    w[0]=1
    totals=np.stack([w@mat for mat in z],axis=1)
    out=np.repeat(totals[:,:,low][:,:,None,:],m,axis=2)
    out[:,:,0,:]+=share[None,None,:]*(totals[:,:,high]-totals[:,:,low])
    orders=[];tie=[];base=[];up=[];targets=[];cols=[];starts=[];limits=[]
    for pair in sorted(set(zip(low.tolist(),high.tolist()))):
        a,b=pair
        if a==b:continue
        matched=np.flatnonzero((low==a)&(high==b))
        for j in range(1,m):
            groups=[matched] if methods[j]!='policy' else [[h] for h in matched]
            for group in groups:
                h=np.array(group)
                h=h[np.argsort(share[h])]
                y=scores[h[0],j-1]
                if len(h)>1:assert np.all(scores[h,j-1]==y)
                order,last=ranks(y)
                end=np.zeros(n,dtype=bool)
                end[last]=True
                starts.append(len(targets))
                cols.extend(j*len(GRID)+h)
                targets.extend(share[h]*n)
                limits.append(len(targets))
                orders.append(order)
                tie.append(end)
                base.append(a);up.append(b)
    # Map the compact list of all active columns into the larger shape after selection.
    slots=np.asarray(cols)
    assert len(slots)==len(set(slots))
    got=select(w,np.asarray(orders,dtype=np.int32),np.asarray(tie),
        np.asarray(starts),np.asarray(limits),np.asarray(targets),np.arange(len(targets)),
        np.asarray(base),np.asarray(up),z[0],z[1])
    flat=out.reshape(len(w),2,-1)
    flat[:,:,slots]+=got.transpose(2,1,0)
    return flat.reshape(len(w),2,m,len(GRID))

def summarize(draws,methods=METHODS,write=table,destination=OUT,controls=None):
    with np.load(destination/'contributions.npz') as p:
        grid=p['budgets']; cost=p['cost'];weight=p['weight']
        original=np.stack([p[key].mean(axis=-1).T for key in ESTIMATORS])
    np.testing.assert_allclose(draws[0],original,atol=1e-11,rtol=0)
    sample=draws[1:]
    with np.load(PREV/'bootstrap.npz') as old:
        np.testing.assert_allclose(sample[:,:,:2],old['samples'][:,:,:2],rtol=0,atol=1e-10)
    # Separate family for the four primary curves and all six primary pairwise differences.
    # Further controls form a separate exploratory family.
    se,lo,hi,slo,shi,crit=intervals(original[:,:4],sample[:,:,:4])
    contrasts=[(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]
    second=[(4,0),(2,4),(3,4),(1,4)] if controls is None else controls
    def stats(pairs):
        x=np.stack([100*(original[:,i]-original[:,j]) for i,j in pairs],axis=1)
        bs=np.stack([100*(sample[:,:,i]-sample[:,:,j]) for i,j in pairs],axis=2)
        return x,intervals(x,bs)
    diffs=[];curves=[];front=[]
    for pairs,group in [(contrasts,'primary'),(second,'control')]:
        x,(stderr,left,right,l,u,val)=stats(pairs)
        print(group,'max-t critical',round(float(val),3),'simultaneous exclusions',
              int(((l>1.e-8)|(u< -1.e-8)).sum()),flush=True)
        for e,est in enumerate(ESTIMATORS):
            for j,(top,ref) in enumerate(pairs):
                for h,b in enumerate(GRID):
                    ix=e,j,h
                    diffs.append(dict(estimator=est,budget=b,method=methods[top],baseline=methods[ref],
                        family=group,change_pp=x[ix],low=left[ix],high=right[ix],se=stderr[ix],
                        simultaneous_lo=l[ix],simultaneous_hi=u[ix]))
    for e,est in enumerate(ESTIMATORS):
        for j,name in enumerate(methods[:4]):
            y=original[e,j]
            lower=np.maximum.accumulate(slo[e,j]);upper=np.maximum.accumulate(shi[e,j])
            for h,b in enumerate(grid):
                ix=e,j,h
                wt=weight[h,j]
                common=dict(estimator=est,method=name,budget=b)
                curves.append(dict(**common,cost=cost[h],value=y[h],low=lo[ix],high=hi[ix],se=se[ix],
                    simultaneous_lo=slo[ix],simultaneous_hi=shi[ix],mean_weight=wt.mean(),
                    ess=wt.sum()**2/(wt@wt),n_positive=int((wt>1.e-10).sum()),max_share=wt.max()/wt.sum()))
                best=np.argmax(y[:h+1])
                front.append(dict(**common,selected_budget=grid[best],cost=cost[best],value=y[best],
                                  low=lower[h],high=upper[h]))
    write('curves',curves);write('pareto',front);write('contrasts',diffs)
    write('budgets',[r for r in curves if r['budget'] in REPORT])
    write('gains',[r for r in diffs if r['budget'] in REPORT])
    for r in diffs:
        if r['family']=='primary' and r['estimator']=='dr' and r['budget'] in [1.,5.,10.]:
            print(r['budget'],r['method'],r['baseline'],*[round(r[k],3) for k in ['change_pp','low','high']])
    np.savez_compressed(destination/'bootstrap.npz',seed=SEED,grid=grid,sample=sample,point=original)

def run(stream=records,methods=METHODS,write=table,destination=OUT,controls=None):
    nb.set_num_threads(min(4,nb.get_num_threads()))
    total=np.zeros((DRAWS+1,2,len(methods),len(GRID)))
    rng=np.random.default_rng(SEED)
    size=0
    for k,d,scores,low,high,q in stream():
        total+=one_fold(d,scores,low,high,q,rng,methods)
        size+=len(d['held'])
        print('bootstrap fold',k,flush=True)
    assert size==9200
    summarize(total/size,methods,write,destination,controls)

if __name__=='__main__':
    with threadpool_limits(3):run()
