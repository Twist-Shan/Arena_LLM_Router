"""Joint design for the frozen 5-dollar policy, stratified by the original five folds."""
from pathlib import Path
import sys,csv
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pairing'))
from pair_design import Trial, coefficients, REQUESTED, VOTES, CAP, M, N, OUT as LAST
OUT=ROOT/'local/adaptive'
OUT.mkdir(exist_ok=True,parents=True)
METHODS=('ips','dr')
RULES=('disagreement','plugin','adaptive','oracle')
SEED=3761
REPS=10000
ROUNDS=5
PRIOR=200.
EXPLORE=.05
K=5
GROUPS=7

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))

class Frame:
    def __init__(self):
        x=self.x=Trial('disagreement')
        self.truth=coefficients()
        self.fold=x.fold
        self.counts=np.bincount(self.fold)
        self.slot=np.repeat(self.fold,47)
        self.base=x.rho[:,None]*x.e
        self.c=x.c[:,None]/(M-1)
        self.m=x.r.copy()
        self.a=np.broadcast_to(x.ca,x.r.shape)
        self.b=np.broadcast_to(x.cb,x.r.shape)
        # For singleton pairs use the candidate's predicted probability of winning.
        # Split candidate-favoured/opposed by the sign of the router policy contrast.
        win=np.where(self.a!=0,self.m,1-self.m)
        fav=np.where(self.a!=0,self.a,self.b)*self.c>0
        self.group=np.where(abs(self.a-self.b)==2,6,
            3*fav.astype(int)+np.digitize(win,[.5,.75]))
        self.bin=(self.group+GROUPS*x.fold[:,None]).ravel()
        # All rules can access these features, never any generated labels.
        assert len(np.unique(self.bin))==GROUPS*K
        self.order=np.lexsort((self.m.ravel(),np.sign(self.c*(self.a-self.b)).ravel(),self.bin))
        self.sizes=np.bincount(self.bin,minlength=K*GROUPS)
        self.batch_counts=np.array([np.diff(np.linspace(0,n,ROUNDS+1,dtype=int)) for n in self.counts]).T
        assert self.counts.sum()==VOTES and self.batch_counts.sum()==VOTES
        np.testing.assert_array_equal(self.batch_counts.sum(0),self.counts)
        np.testing.assert_allclose(self.totals(self.base),1.,atol=1e-12)
    def totals(self,v):
        return np.bincount(self.fold,v.sum(1),minlength=K)
    def norm(self,v):
        return v/self.totals(v)[self.fold,None]
    def g(self,method):
        if method=='ips':return self.a,self.b
        return (self.a-self.b)*(1-self.m),-(self.a-self.b)*self.m
    def second(self,method,p):
        u,v=self.g(method)
        return p*u**2+(1-p)*v**2
    def policy(self,method,rule,oracle_p=None):
        if rule=='disagreement':return self.base
        if rule in ('plugin','adaptive'):p=self.m
        elif rule=='oracle':
            assert oracle_p is not None
            p=oracle_p
        else:raise ValueError(rule)
        return self.norm(abs(self.c)*np.sqrt(self.second(method,p)))
    def probabilities(self,t):
        return self.x.probabilities(self.truth[(CAP,t)])
    def moments(self,method,p):
        u,v=self.g(method)
        mu=self.totals(self.c*(p*u+(1-p)*v))
        return mu,self.c**2*self.second(method,p)
    def variance(self,mu,numer,q):
        return ((self.totals(numer/q)-mu**2)/self.counts).sum()

def verify_static():
    f=Frame()
    print('groups',f.sizes,'fold sizes',f.counts,'waves',f.batch_counts.sum(1))
    rows=[];decomp=[]
    with (LAST/'exact.csv').open() as z:
        old={(r['method'],float(r['target'])):float(r['variance']) for r in csv.DictReader(z)
             if r['mode']=='disagreement'}
    for t in REQUESTED:
        p=f.probabilities(t)
        for method in METHODS:
            mu,num=f.moments(method,p)
            plugin=f.x.ref_gain if method=='dr' else 0.
            np.testing.assert_allclose(mu.sum()+plugin,t,atol=1e-10)
            q=f.policy(method,'oracle',p)
            q0=f.base
            cond=q/q.sum(1,keepdims=True)
            baseline=f.variance(mu,num,q0)
            np.testing.assert_allclose(baseline,old[method,t],atol=1.e-12)
            lower=((f.totals(np.sqrt(num))**2-mu**2)/f.counts).sum()
            # Oracle restricted to varying only one component of the joint design.
            fixpair=f.x.e
            best_prompt=f.norm(np.sqrt((num/fixpair).sum(1,keepdims=True))*fixpair)
            pair_only=f.x.rho[:,None]*cond
            qm=f.policy(method,'plugin')
            # Oracle group multipliers with the same within-bin law as the adaptive method.
            b=np.bincount(f.bin,qm.ravel())
            h=np.bincount(f.bin,(num/qm).ravel())
            group_opt=f.norm(qm*np.sqrt(h/b)[f.bin].reshape(qm.shape))
            policies=dict(disagreement=q0,prompt_only=best_prompt,pair_only=pair_only,plugin=qm,
                          group_oracle=group_opt,oracle=q)
            for name,design in policies.items():
                np.testing.assert_allclose(f.totals(design),1.,atol=1.e-12)
                assert (design>0).all()
                v=f.variance(mu,num,design)
                assert v>=lower-1e-11
                if name=='oracle':np.testing.assert_allclose(v,lower,atol=1.e-12)
                rows.append(dict(target=t,method=method,rule=name,variance=v,
                          reduction_pct=100*(1-v/baseline),sd=np.sqrt(v)))
                pri=design.sum(1)
                candidate=design/pri[:,None]
                dist=np.sum(abs(design-q0),axis=1)
                decomp.append(dict(target=t,method=method,rule=name,
                    joint_TV=np.sum(dist)/(2*K),prompt_TV=abs(pri-f.x.rho).sum()/(2*K),
                    pair_TV=(pri@abs(candidate-f.x.e).sum(1))/(2*K),
                    head_share=design[:,abs(f.x.slope)==2].sum()/K))
    write('analytic',rows)
    write('design_shift',decomp)
    for r in rows:
        if r['target']==1:print(r)
if __name__=='__main__':
    with threadpool_limits(1):verify_static()
