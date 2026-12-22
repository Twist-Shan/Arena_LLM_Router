"""Quantify the opportunity cost of excluding the other 23 models."""
from analysis import (NAMES,I,J,P,N,OUT,batches,solve,SEED,draw_weights,write,pseudo,
                      diff,threadpool_limits,np,basic_ci,assign,selected_counts,ranks)
def main():
    rng=np.random.default_rng(SEED)
    totals={}; tests={}; rows=[]
    for k,d,(x,_) in batches():
        n=len(x); c=d['cost']; mu=x.mean(0)
        frontier=solve(c,mu[None,:]); frontier.x=c[[frontier.start[0]]+[a[3] for a in frontier.steps]]
        delta=diff(x)
        sorted_gap=np.sort(delta,axis=0)[::-1]
        q=np.arange(n+1)[:,None]/n
        cost=q*c[I]+(1-q)*c[J]
        val=mu[J]+np.vstack((np.zeros(P),sorted_gap.cumsum(axis=0)/n))
        random=frontier.value(cost)
        same_mix=q*mu[I]+(1-q)*mu[J]
        count=(delta>delta.mean(0)).sum(0)
        net=val-random
        idx=np.arange(P)
        top=np.argmax(net,axis=0)
        matched=(count,idx)
        best=(top,idx)
        assert (random>=same_mix-1e-10).all()
        assert np.all(net[best]<=np.max(val-same_mix,axis=0)+1e-11)
        assert np.allclose((val-same_mix)[matched],np.max(val-same_mix,axis=0))
        a=dict(cap_pp=100*(val-same_mix)[matched],cost_cap=cost[matched],
            pred_cap_pct=100*val[matched],random25_at_cap_pct=100*random[matched],
            penalty_pp=100*(random-same_mix)[matched],net_at_cap_pp=100*net[matched],
            best_net_pp=100*net[best],best_cost=cost[best],best_i_share=top/n,
            best_routed_pct=100*val[best],best_random25_pct=100*random[best])
        for key,v in a.items():totals[key]=totals.get(key,0)+v*n/N
        totals['positive_folds']=totals.get('positive_folds',0)+(net[best]>1e-10).astype(int)
        # Independent check of production contrasts vs using R1 alone.
        w=draw_weights(n,rng)
        dr=pseudo(d)[1]
        r1,pro,sonnet,gemma=7,11,6,12
        assert c[r1]<5<c[pro]
        slope=x[:,pro]-x[:,r1]
        frac=(5-c[r1])/(c[pro]-c[r1])
        prefix=selected_counts(w,ranks(slope),np.array([frac]))
        gain=prefix(dr[:,pro]-dr[:,r1])[:,0]
        # In all bootstrap draws there are enough positively predicted upgrades.
        assert ((w@(slope>0).astype(float))>=frac*n).all()
        qdiff=x[:,sonnet]-x[:,gemma]
        cutoff=(w@qdiff)/n
        policy=(qdiff[None,:]>cutoff[:,None])
        cost_top=c[gemma]+(c[sonnet]-c[gemma])*(w*policy).sum(1)/n
        assert cost_top.min()>c[r1]
        top_gain=w@(dr[:,gemma]-dr[:,r1])+(w*policy)@(dr[:,sonnet]-dr[:,gemma])
        for label,val0 in [('R1_Pro_5_vs_R1',gain),('Sonnet_Gemma_cap_vs_R1',top_gain)]:
            tests[label]=tests.get(label,0)+val0*100/N
    for p in np.argsort(-totals['best_net_pp']):
        rows.append(dict(i=NAMES[I[p]],j=NAMES[J[p]],**{k:v[p] for k,v in totals.items()}))
    write('opportunity',rows)
    write('vs_r1',[dict(contrast=key,**basic_ci(val,'dr_pp')) for key,val in tests.items()])
    print('Pairs with positive net potential in 5/5 folds:',sum(totals['positive_folds']==5))
    print('Pairs with mean best net above .5 pp:',sum(totals['best_net_pp']>=.5))
    for p in np.argsort(-totals['best_net_pp'])[:12]:
        print(I[p],J[p],np.round([v[p] for v in totals.values()],3))
    print([basic_ci(v,'dr_pp') for v in tests.values()])
if __name__=='__main__':
    with threadpool_limits(3):main()
