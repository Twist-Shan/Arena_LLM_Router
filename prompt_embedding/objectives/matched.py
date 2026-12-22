"""Control at ten budget caps: all three use only the common-overlap preference sample."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from data import cf,SRC,OUT,NAMES,SEED,GRID,DRAWS,REPORT,table,bt,apply,average,fit_probs,expit,meanwin,pseudo,ranks
from train_rules import value_fit,rank_fit,PAIR_SEED
from evaluate_rules import records
from bootstrap import select,nb
from intervals import intervals

def matched():
    data,_,names=cf.source()
    ix=np.flatnonzero(data[7]>=0)
    eligible=np.array([names.index(n) for n in NAMES])
    with np.load(SRC/'design.npz') as f:
        day=f['t'].astype('datetime64[D]')
        keep=(day>=np.datetime64('2025-05-29'))&np.isin(f['a'],eligible)&np.isin(f['b'],eligible)
        weeks=np.minimum((day[keep]-np.datetime64('2025-05-29')).astype(int)//7,7)
        zh=(f['lang'][keep]=='zh').astype(int)
    ii=ix[keep]
    ids=data[0][ii];tags=data[4][ii];fold=data[7][ii];y=data[3][ii]
    mapper=np.full(len(names),-1)
    mapper[eligible]=np.arange(25)
    a,b=mapper[data[1][ii]],mapper[data[2][ii]]
    _,g,c=np.unique(ids,return_inverse=True,return_counts=True)
    w=1./c[g]
    rng=np.random.default_rng(SEED)
    result=np.zeros((DRAWS+1,2,4,len(REPORT)))
    for k,d,_,lo,hi,share in records():
        tr=fold!=k
        gid,tg=np.unique(g[tr],return_inverse=True)
        with np.load(OUT/f'inputs_{k}.npz') as t:
            X,T=t['X'],t['T']
            ctrl=t['control']
            np.testing.assert_array_equal(gid,t['train_ids'])
        Z=np.zeros((len(y),10))
        Z[tr]=X[tg]
        reward=np.full((len(y),25),np.nan)
        for j in range(5):
            if k==j:continue
            train=tr&(fold!=j)
            val=fold==j
            assert set(ids[train]).isdisjoint(ids[val|~tr])
            reg=bt(Z,a,b,y,train,25)
            U=apply(Z[val],reg)
            e,_=fit_probs(a,b,weeks,zh,tags,w,train,val,25)
            rows=np.arange(len(U))
            A,B=a[val],b[val]
            r=expit(U[rows,A]-U[rows,B])
            residual=(y[val]-r)/(e*24.)
            values=meanwin(U)
            values[rows,A]+=residual
            values[rows,B]-=residual
            reward[val]=values
        assert np.isfinite(reward[tr]).all() and np.isnan(reward[~tr]).all()
        value=average(reward[tr],tg)
        scores=[];ties=[];bases=[];up=[];goals=[];cols=[]
        idx=np.searchsorted(GRID,REPORT)
        rankings={}
        for h,t in enumerate(idx):
            L,H,q=lo[t],hi[t],share[t]
            if L==H:continue
            target=value[:,H]-value[:,L]
            if (L,H) not in rankings:
                rankings[L,H]=rank_fit(X,target,np.random.SeedSequence([PAIR_SEED,k,L,H]))
            policy,_=value_fit(X,target,q)
            for j,v in enumerate([ctrl[:,H]-ctrl[:,L],T@rankings[L,H],T@policy]):
                order,last=ranks(v)
                end=np.zeros(len(order),bool);end[last]=True
                scores.append(order);ties.append(end);bases.append(L);up.append(H)
                goals.append(q*len(T));cols.append((j+1,h))
        n=len(T)
        z=np.stack(pseudo(d)[:2])
        draws=np.zeros((DRAWS+1,n),np.int16)
        for start in range(0,len(draws),100):
            length=min(100,len(draws)-start)
            tmp=rng.integers(n,size=(length,n))+np.arange(length)[:,None]*n
            draws[start:start+length]=np.bincount(tmp.ravel(),minlength=n*length).reshape(-1,n)
        draws[0]=1
        total=np.stack([draws@v for v in z],axis=1)
        result+=total[:,:,None,lo[idx]]
        result[:,:,0]+=share[idx]*(total[:,:,hi[idx]]-total[:,:,lo[idx]])
        ids1=np.arange(len(cols))
        pref=select(draws,np.asarray(scores,dtype=np.int32),np.asarray(ties),ids1,ids1+1,
                   np.asarray(goals),ids1,np.asarray(bases),np.asarray(up),z[0],z[1])
        for ci,(j,h) in enumerate(cols):result[:,:,j,h]+=pref[ci].T
        print('matched fold',k,flush=True)
    result/=9200
    with np.load(OUT/'bootstrap.npz') as old:
        z=old['sample']
        for j,prior in [(0,0),(1,4)]:
            np.testing.assert_allclose(result[1:,:,j,:],z[:,:,prior,:][:,:,idx],rtol=0,atol=1e-10)
    methods=['random','logloss','ranking','policy']
    pairs=[(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]
    diff=np.stack([100*(result[:,:,x]-result[:,:,y]) for x,y in pairs],axis=2)
    se,lower,upper,sl,sh,cval=intervals(diff[0],diff[1:])
    rows=[]
    for ie,est in enumerate(('ips','dr')):
        for j,(x,y) in enumerate(pairs):
            for h,cap in enumerate(REPORT):
                v=ie,j,h
                row=dict(estimator=est,budget=cap,method=methods[x],baseline=methods[y],
                         gain=diff[0][v],low=lower[v],high=upper[v],
                         simultaneous_lo=sl[v],simultaneous_hi=sh[v])
                rows.append(row)
                if est=='dr' and cap in (1,5,10) and y==0:
                    print(cap,methods[x],*[round(row[t],3) for t in ('gain','low','high')])
    table('matched',rows)
    print('matched simultaneous exclusions',int(((sl>1e-8)|(sh< -1e-8)).sum()))
if __name__=='__main__':
    nb.set_num_threads(min(4,nb.get_num_threads()))
    with threadpool_limits(1):matched()
