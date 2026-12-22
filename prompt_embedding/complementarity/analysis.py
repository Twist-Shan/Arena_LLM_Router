"""Evaluate every unordered pair using cached, prompt-grouped cross-fitted scores."""
from pathlib import Path
import sys, json, csv
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'assignment'))
from evaluate import batches,pseudo,assign,ranks,REPORT,DRAWS,SEED
from intervals import intervals,selected_counts
from frontier import solve
OUT=ROOT/'local/complementarity'
OUT.mkdir(parents=True,exist_ok=True)
META=json.loads((ROOT/'local/ope/cohort.json').read_text(encoding='utf8'))
NAMES=META['models']
N= META['prompts']
M=len(NAMES)
I,J=np.triu_indices(M,1)
P=len(I)
B=np.r_[REPORT,np.inf]
assert (N,M,P)==(9200,25,300)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def diff(z):
    return z[...,I]-z[...,J]
def order_cols(z):
    return np.argsort(-z,axis=0,kind='stable')
def ranks_desc(z):
    return np.argsort(np.argsort(-z,kind='stable'),kind='stable')+1
def correlation(a,b):
    return float(spearmanr(a,b).statistic)
def draw_weights(n,rng):
    draw=rng.integers(n,size=(DRAWS+1,n))
    draw[0]=np.arange(n)
    return np.bincount((draw+np.arange(len(draw))[:,None]*n).ravel(),minlength=len(draw)*n).reshape(-1,n)
def basic_ci(x,key):
    lo,hi=np.quantile(x[1:],[.025,.975],axis=0)
    return {key:x[0],key+'_lo':lo,key+'_hi':hi}
def family_ci(x,key):
    se,lo,hi,cl,ch,critical=intervals(x[0],x[1:])
    return {key:x[0],key+'_lo':lo,key+'_hi':hi,key+'_sim_lo':cl,key+'_sim_hi':ch},float(critical)
def subset_row(cols,k):
    return {key:a[k] for key,a in cols.items()}

def pair_boot(w,x,ips,dr):
    """Recompute thresholds and random fractions on each common prompt bootstrap.
    Start with fixed selections by matrix multiplication. Correct all threshold crossings.
    Return sums, not means. The first row is the unresampled sample.
    """
    n=len(x)
    dx=diff(x)
    mu=dx.mean(0)
    a=(dx>mu).astype(float)
    flip=(dx>0).astype(float)
    dy,dz=diff(ips),diff(dr)
    mat=np.column_stack((a,a*dy,a*dz,flip*dz))
    weighted=w.astype(float)
    count,sel_y,sel_z,fz=np.split(weighted@mat,4,axis=1)
    means=diff(weighted@x)/n
    # Adjust only the entries lying between the original and resampled means.
    for p in range(P):
        seq=np.argsort(dx[:,p])
        v=dx[seq,p]
        t0=n-int(a[:,p].sum())
        t1=np.searchsorted(v,means[:,p],side='right')
        width=abs(t1-t0)
        row=np.repeat(np.arange(len(w)),width)
        idx=seq[(np.minimum(t1,t0)-np.cumsum(width)+width)[row]+np.arange(len(row))]
        change=w[row,idx]*np.sign(t0-t1[row])
        for out,adj in [(count,change),(sel_y,change*dy[idx,p]),(sel_z,change*dz[idx,p])]:
            out[:,p]+=np.bincount(row,weights=adj,minlength=len(w))
    q=count/n
    assert q.min()>=0 and q.max()<=1
    y,z=diff(weighted@ips),diff(weighted@dr)
    ans=np.stack((sel_y-q*y,sel_z-q*z,fz-z,fz),axis=1)
    np.testing.assert_allclose(ans[0],np.stack([((a-a.mean(0))*dy).sum(0),
        ((a-a.mean(0))*dz).sum(0),((flip-1)*dz).sum(0),(flip*dz).sum(0)]),atol=1e-9)
    for r in [1,149,1731]:
        b=(dx>dx.T.dot(w[r])/n).astype(float)
        np.testing.assert_allclose(ans[r,1],(w[r][:,None]*(b-w[r]@b/n)*dz).sum(0),atol=1e-9)
    return ans
def pair_measures(x,s,cost,ips,dr,d):
    n=len(x)
    dx=diff(x); ds=diff(s); dy=diff(dr)
    mu=dx.mean(0)
    a=(dx>mu).astype(float)
    q=a.mean(0); f=(dx>0).astype(float)
    cap=abs(dx-mu).mean(0)/2
    flip=(abs(dx).mean(0)-abs(mu))/2
    ordered=np.take_along_axis(dx,order_cols(dx),axis=0)
    direct=np.maximum.accumulate(np.cumsum(ordered-mu,axis=0),axis=0)[-1]/n
    fref=np.maximum(x[:,I],x[:,J]).mean(0)-np.maximum(x.mean(0)[I],x.mean(0)[J])
    err=max(abs(direct-cap).max(),abs(fref-flip).max(),abs(((a-q)*dx).mean(0)-cap).max())
    assert err<1e-11 and np.all(flip<=cap+1e-12)
    half=np.stack([assign(col,.5) for col in dx.T],axis=1)
    full=(ds>ds.mean(0)).astype(float)
    out=dict(pred_i_pct=x.mean(0)[I]*100,pred_j_pct=x.mean(0)[J]*100,
       abs_gap_pp=abs(mu)*100,cap_pp=cap*100,flip_pp=np.maximum(0,flip)*100,
       i_share_cap=q,cost_cap=q*cost[I]+(1-q)*cost[J],
       i_share_flip=f.mean(0),cost_flip=f.mean(0)*cost[I]+(1-f.mean(0))*cost[J],
       pred_routed_flip_pct=100*np.maximum(x[:,I],x[:,J]).mean(0),
       dr_routed_cap_pct=100*(dr[:,J]+a*dy).mean(0),
       dr_routed_flip_pct=100*(dr[:,J]+f*dy).mean(0),
       pred_half_pp=100*((half-.5)*dx).mean(0),dr_half_pp=100*((half-.5)*dy).mean(0),
       full_cap_pp=50*abs(ds-ds.mean(0)).mean(0),
       full_flip_pp=50*(abs(ds).mean(0)-abs(ds.mean(0))),
       full_dr_pp=100*((full-full.mean(0))*dy).mean(0))
    for label,opts in [('time',dict(propensity='time')),('pooled',dict(propensity='pooled')),('bt',dict(reg='bt'))]:
        out['dr_'+label+'_pp']=100*((a-q)*diff(pseudo(d,**opts)[1])).mean(0)
    return out,err

def plans(x,cost):
    """All pairs at every price cap. Prefix solver, maximizing predicted absolute value."""
    n=len(x); p=np.arange(P)
    l,h=np.where(cost[I]<=cost[J],I,J),np.where(cost[I]<=cost[J],J,I)
    delta=x[:,h]-x[:,l]
    order=order_cols(delta)
    ranked=np.take_along_axis(delta,order,axis=0)
    prefix=np.vstack((np.zeros(P),np.cumsum(ranked,axis=0)))
    positive=(delta>0).mean(0)
    cheap=cost[l]; step=cost[h]-cheap
    mu=x.mean(0)
    for b in B:
        feasible=cheap<=b
        cap=np.divide(b-cheap,step,out=np.ones(P),where=step>0)
        q=np.minimum(positive,np.clip(cap,0,1))
        f=q*n; t=f.astype(int)
        val=mu[l]+(prefix[t,p]+(f-t)*ranked[np.minimum(n-1,t),p])/n
        cost_used=cheap+q*step
        assert np.all(cost_used[feasible]<=b+1e-10)
        val[~feasible]=-np.inf
        # Among numerically equal values, prefer a single model, then lower cost.
        best=np.flatnonzero(val>=val.max()-1e-12)
        mix=(q>1e-12)&(q<1-1e-12)
        win=best[np.lexsort((best,cost_used[best],mix[best]))[0]]
        qi=np.where(l==I,1-q,q)
        yield b,feasible,win,qi,cost_used,val,int(l[win]),int(h[win]),float(q[win]),float(np.clip(cap[win],0,1))

def budget_boot(w,x,cost,cal,ips,dr,k):
    """Pair choice is made on scores only. Freeze it, then enforce each price cap anew."""
    n=len(x); mu=cal.mean(0)
    line=solve(cost,mu[None,:])
    line.x=cost[[line.start[0]]+[step[3] for step in line.steps]]
    scores=(x,ips,dr)
    tot=[w.astype(float)@z for z in scores]
    boot=np.empty((len(w),len(B),3,4))
    rows=[]; candidates=[]
    for t,(b,ok,p,qi,spend,val,lo,hi,q,limit) in enumerate(plans(x,cost)):
        # Ignore outcomes when selecting all three deployment strategies.
        fixed=np.argmax(np.where(cost<=b,mu,-np.inf))
        random=line.policy(b,M)[0]
        delta=x[:,hi]-x[:,lo]
        maxq=(w@(delta>0).astype(float))/n
        rem=np.minimum(maxq,limit)
        probs=assign(delta,q)
        np.testing.assert_allclose(np.mean(x[:,lo]+probs*delta),val[p],atol=1e-11,rtol=0)
        if 0<limit<1:
            prefix=selected_counts(w,ranks(delta),np.array([limit]))
        for e,z in enumerate(scores):
            v=z[:,hi]-z[:,lo]; upper=w@np.where(delta>0,v,0.)
            if 0<limit<1:
                upper=np.where(maxq>limit+1e-12,prefix(v)[:,0],upper)
            if limit==0:upper[:]=0
            zlo,zhi=tot[e][:,lo],tot[e][:,hi]
            boot[:,t,e,:]=np.column_stack((zlo+upper,zlo+rem*(zhi-zlo),tot[e]@random,tot[e][:,fixed]))
            np.testing.assert_allclose(boot[0,t,e,0],np.sum(z[:,lo]+probs*v),atol=1e-8,rtol=0)
        record=dict(budget=b,fold=k,n=n,low=NAMES[lo],high=NAMES[hi],high_share=q,
            spent=spend[p],random=' | '.join(f'{NAMES[j]} {random[j]:.6f}' for j in np.flatnonzero(random>1e-12)),
            fixed=NAMES[fixed],fixed_cost=cost[fixed],random_cost=cost@random)
        for e,label in enumerate(['pred','ips','dr']):
            y=boot[0,t,e]*100/n
            record[label+'_pct']=y[0]
            for j,base in enumerate(['matched','random','fixed'],1):
                record[label+'_vs_'+base+'_pp']=y[0]-y[j]
        rows.append(record)
        candidates.append(dict(feasible=ok.astype(int),i_share=qi,cost=spend,
           pred_pct=np.where(ok,val*100,0),wins=np.arange(P)==p))
    return boot,rows,candidates


def summarize_pairs(pair,meta,direct,foldcaps):
    # Confidence family for the allocation question, including IPS and DR.
    ci,crit=family_ci(pair[:,:2],'gain')
    for j,z in enumerate(['ips','dr']):
        meta.update({key.replace('gain',z+'_pp'):arr[j] for key,arr in ci.items()})
    ci2,crit2=family_ci(pair[:,2:],'flip')
    for j,z in enumerate(['i','j']):
        meta.update({key.replace('flip','dr_flip_vs_'+z+'_pp'):arr[j] for key,arr in ci2.items()})
    # A pointwise joint interval on the smaller contrast relative to BOTH fixed arms.
    se=pair[1:,2:].std(0,ddof=1)
    z=np.divide(pair[1:,2:]-pair[0,2:],se,out=np.zeros_like(pair[1:,2:]),where=se>1e-11)
    r=np.quantile(abs(z).max(1),.95,axis=0)*se
    meta.update(dr_flip_min_pp=pair[0,2:].min(0),
        dr_flip_min_lo=(pair[0,2:]-r).min(0),dr_flip_min_hi=(pair[0,2:]+r).min(0))
    for key in ['cap','flip','full_cap','dr','pred_half']:
        meta[key+'_rank']=ranks_desc(meta[key+'_pp'])
    meta['fold_top10']=np.sum([ranks_desc(c)<=10 for c in foldcaps],axis=0)
    meta['direct_votes']=direct[I,J]
    write('pairs',[dict(i=NAMES[I[p]],j=NAMES[J[p]],**subset_row(meta,p))
                  for p in np.argsort(-meta['cap_pp'])])
    quintiles=np.array_split(np.argsort(meta['cap_pp']),5)
    rows=[]
    for label,ids in [(str(i+1),z) for i,z in enumerate(quintiles)]+[('top_minus_bottom',None),('all',np.arange(P))]:
        def avg(v):
            if ids is None:return v[...,quintiles[-1]].mean(-1)-v[...,quintiles[0]].mean(-1)
            return v[...,ids].mean(-1)
        rows.append(dict(group=label,cap_pp=avg(meta['cap_pp']),flip_pp=avg(meta['flip_pp']),
           **basic_ci(avg(pair[:,1]),'dr_pp'),**basic_ci(avg(pair[:,0]),'ips_pp'),
           dr_half_pp=avg(meta['dr_half_pp']),dr_time_pp=avg(meta['dr_time_pp']),
           dr_pooled_pp=avg(meta['dr_pooled_pp']),dr_bt_pp=avg(meta['dr_bt_pp'])))
    write('groups',rows)
    valid=dict(critical_alloc=crit,critical_flip=crit2,
        simultaneous_positive_dr=int((meta['dr_pp_sim_lo']>0).sum()),
        simultaneous_positive_ips=int((meta['ips_pp_sim_lo']>0).sum()),
        simultaneous_positive_vs_both=int((ci2['flip_sim_lo'].min(0)>1e-9).sum()),
        positive_dr_pointwise=int((meta['dr_pp_lo']>0).sum()),
        cap_above_2=int((meta['cap_pp']>=2).sum()),flip_above_1=int((meta['flip_pp']>=1).sum()),
        med_cap=float(np.median(meta['cap_pp'])),med_flip=float(np.median(meta['flip_pp'])),
        top10_overlap_full=int(((meta['cap_rank']<=10)&(meta['full_cap_rank']<=10)).sum()))
    for a,b in [('cap',k) for k in ['dr','ips','dr_bt','dr_time','dr_pooled','full_cap','flip','abs_gap']]+[
        ('pred_half','dr_half'),('full_cap','full_dr'),('flip','abs_gap'),('flip','dr_flip_min')]:
        valid['rho_'+a+'_'+b]=correlation(meta[a+'_pp'],meta[b+'_pp'])
    for label in ['cap','flip']:
        cut=meta[label+'_pp']
        for estimator in ['dr','ips']:
            v=meta[estimator+'_pp']
            rho=[correlation(cut[(I!=i)&(J!=i)],v[(I!=i)&(J!=i)]) for i in range(M)]
            valid[label+'_'+estimator+'_drop_one_model_range']=[min(rho),max(rho)]
    print('Bootstrap and ranks',valid,flush=True)
    return valid

def summarize_budget(boot,byfold,plans_by_fold):
    write('budget_folds',byfold)
    # Include deployed single, global mixture and own same-share mixture as baselines.
    contrasts=boot[:,:,1:,:1]-boot[:,:,1:,1:]
    ci,crit=family_ci(contrasts,'gap')
    rows=[]; allpairs=[]
    weights=np.array([a['n'] for a in byfold if a['budget']==B[0]])/N
    for t,b in enumerate(B):
        folds=[a for a in byfold if a['budget']==b]
        def avg(key):return float(weights@np.array([f[key] for f in folds]))
        labels=[]
        for f in folds:
            q=f['high_share']
            labels.append(' + '.join([a for a,r in [(f['low'],1-q),(f['high'],q)] if r>1e-12]))
        modal=max(dict.fromkeys(labels),key=labels.count)
        row=dict(budget=b,modal_pair=modal,modal_folds=labels.count(modal),
            high_share_if_stable=avg('high_share') if len(set(labels))==1 and ' + ' in modal else '',
            cost=avg('spent'),random_cost=avg('random_cost'),fixed_cost=avg('fixed_cost'),
            pred_pct=boot[0,t,0,0],dr_pct=boot[0,t,2,0],ips_pct=boot[0,t,1,0])
        for l,base in enumerate(['matched','random','fixed']):
            row['pred_vs_'+base+'_pp']=boot[0,t,0,0]-boot[0,t,0,l+1]
            for e,z in enumerate(['ips','dr']):
                row[z+'_'+base+'_pct']=boot[0,t,1+e,1+l]
                row.update({key.replace('gap',z+'_vs_'+base+'_pp'):v[t,e,l] for key,v in ci.items()})
        rows.append(row)
        items=[r[t] for r in plans_by_fold]
        ok=np.sum([f['feasible'] for f in items],axis=0)
        def measure(z):return weights@np.array([f[z] for f in items])
        v=measure('pred_pct');qi=measure('i_share');spend=measure('cost')
        wins=np.sum([f['wins'] for f in items],axis=0)
        for p in np.argsort(-np.where(ok==5,v,-np.inf),kind='stable'):
            allpairs.append(dict(budget=b,i=NAMES[I[p]],j=NAMES[J[p]],feasible_folds=ok[p],
                selected_folds=wins[p],i_share=qi[p] if ok[p]==5 else '',
                cost=spend[p] if ok[p]==5 else '',pred_pct=v[p] if ok[p]==5 else ''))
        print(b,modal,labels.count(modal),*[round(row['dr_vs_'+z+'_pp'],3) for z in ['matched','random','fixed']])
    write('budget',rows);write('budget_all_pairs',allpairs)
    return crit
def main():
    rng=np.random.default_rng(SEED)
    seen=[]; direct=np.zeros((M,M),int); meta={}; foldcaps=[]
    pair=np.zeros((DRAWS+1,4,P));budget=np.zeros((DRAWS+1,len(B),3,4))
    plans_by_fold=[];byfold=[];folds=[];err=0
    models=np.zeros((4,M))
    for k,d,(x,s) in batches():
        n=len(x);cost=d['cost'];ips,dr,_=pseudo(d)
        seen.extend(d['group_ids'])
        np.add.at(direct,(np.minimum(d['a'],d['b']),np.maximum(d['a'],d['b'])),1)
        np.testing.assert_allclose(x.mean(1),.5,atol=1e-11,rtol=0)
        models+=np.array([cost,100*x.mean(0),100*dr.mean(0),100*ips.mean(0)])*n/N
        f,er=pair_measures(x,s,cost,ips,dr,d)
        err=max(err,er)
        foldcaps.append(f['cap_pp'])
        for key,z in f.items():meta[key]=meta.get(key,0)+z*n/N
        w=draw_weights(n,rng)
        part=pair_boot(w,x,ips,dr)
        for p in range(P):
            folds.append(dict(fold=k,n=n,i=NAMES[I[p]],j=NAMES[J[p]],cap_pp=f['cap_pp'][p],
                flip_pp=f['flip_pp'][p],i_share=f['i_share_cap'][p],dr_pp=part[0,1,p]*100/n,ips_pp=part[0,0,p]*100/n))
        pair+=part*(100/N)
        block,rows,candidates=budget_boot(w,x,cost,d['calibration'],ips,dr,k)
        budget+=block*(100/N)
        plans_by_fold.append(candidates);byfold.extend(rows)
        print('Completed fold',k,n,flush=True)
    assert sorted(seen)==list(range(N)) and direct.sum()==9362 and direct[I,J].min()==3
    write('pair_folds',folds)
    write('models',[dict(index=j,model=NAMES[j],usd_per_1000=models[0,j],pred_pct=models[1,j],
         dr_pct=models[2,j],ips_pct=models[3,j],ballots=int((direct[:,j]+direct[j,:]).sum()))
         for j in np.argsort(-models[1])])
    valid=summarize_pairs(pair,meta,direct,foldcaps)
    valid['budget_critical']=summarize_budget(budget,byfold,plans_by_fold)
    valid.update(draws=DRAWS,seed=SEED,pairs=P,n=N,votes=int(direct.sum()),max_abs_formula_error=float(err))
    (OUT/'checks.json').write_text(json.dumps(valid,indent=2)+'\n',encoding='utf8')
    np.savez_compressed(OUT/'bootstrap.npz',pair=pair,budget=budget)

if __name__=='__main__':
    with threadpool_limits(4):main()
