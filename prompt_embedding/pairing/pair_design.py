"""Four logging designs on the same panel, with an extra uniform-prompt control."""
import csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'power'))
from truth import Design,OUT as PREV,REQUESTED,GRID,SEED_SIM,M,N,threadpool_limits
from design_power import I,J
OUT=ROOT/'local/pairing'
OUT.mkdir(exist_ok=True,parents=True)
CAP=5
RUNS=10000
VOTES=9362
PRIMARY=['arena','uniform','candidate','disagreement']
MODES=PRIMARY+['iid_candidate']
BOOT_SEED=5939
DRAW_SEED=16139
def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def levels(mode):
    if mode in ('arena','uniform'):return GRID
    return sorted(set(REQUESTED+[.7,.8,.85,.9,.95,1.05,1.1,1.15,1.2,1.5,1.6,1.7,1.8,1.9,2.1,2.2,2.3,2.5,4.]))
def calibrated(x):
    with (PREV/'exact.csv').open() as f:
        values={(CAP,float(t['target'])):float(t['coefficient']) for t in csv.DictReader(f) if int(t['cap'])==CAP}
    for key in sorted(set(GRID+levels('candidate'))):
        if (CAP,key) not in values:values[(CAP,key)]=x.calibrate(key)
        assert abs(x.gain(values[(CAP,key)])-key)<1e-9
    return values

class Trial(Design):
    def __init__(self,mode):
        super().__init__(CAP)
        assert self.n==VOTES and self.high==11 and self.low==7
        assert mode in MODES
        self.mode=mode
        self.resample=mode in ('disagreement','iid_candidate')
        with np.load(PREV/'panel.npz') as f:self.fold=f['fold']
        self.strata=[np.flatnonzero(self.fold==k) for k in range(5)]
        np.testing.assert_array_equal(np.concatenate(self.strata),np.arange(self.n))
        if mode=='uniform':
            self.e.fill(1/300.)
        elif mode!='arena':
            # First pick a router candidate uniformly, then one of its 24 opponents.
            self.e[:]=np.abs(self.slope)[None,:]/48.
            np.testing.assert_allclose(self.e.sum(1),1.)
        assert self.e.min()>0 and self.e.sum(1).max()<=1+1e-12
        self.rho=np.ones(self.n)
        self.hits=np.ones(self.n)
        if self.resample:
            for ix in self.strata:
                priority=self.weight[ix].copy()
                if mode=='disagreement':priority*=np.abs(self.delta[self.g[ix]])
                self.rho[ix]=priority/priority.sum()
                self.hits[ix]=self.rho[ix]*len(ix)
                assert self.rho[ix].min()>0
        assert abs(self.hits.sum()-VOTES)<1e-8
    def diagnostics(self):
        head=np.abs(self.slope)==2
        raised=self.delta[self.g]>.5
        if self.resample:
            unique=0.
            for ix in self.strata:
                probs=np.bincount(self.g[ix],self.rho[ix],minlength=N)
                unique+=np.sum(1.-(1.-probs)**len(ix))
        else:unique=N
        return dict(mode=self.mode,n_votes=self.n,expected_relevant=self.hits@self.e.sum(1),
              expected_head_to_head=self.hits@self.e[:,head].sum(1),
              expected_unique=unique,expected_upgrade_share=self.hits[raised].sum()/VOTES,
              min_relevant_probability=self.e.min(),max_relevant_probability=self.e.max())
    def exact(self,coef):
        if not self.resample:return self.moments(coef,'context')
        # For stratum k, a draw contributes c_i / (n_k rho_i) times its pair score.
        p=self.probabilities(coef)
        den=self.e*(M-1)
        out=[]
        for corrected in [False,True]:
            summean=self.ref_gain if corrected else 0.
            sumvar=0.
            one=(self.slope*(1-self.r) if corrected else self.ca)/den
            zero=(-self.slope*self.r if corrected else self.cb)/den
            mean=(self.e*(p*one+(1-p)*zero)).sum(1)
            second=(self.e*(p*one**2+(1-p)*zero**2)).sum(1)
            for ix in self.strata:
                mu=self.c[ix]@mean[ix]
                summean+=mu
                sumvar+=((self.c[ix]**2/self.rho[ix])@second[ix]-mu*mu)/len(ix)
            out.append((summean,sumvar))
        return out
def prepare():
    coefs=calibrated(Trial('arena'))
    table('truth',[dict(target=k[1],coefficient=v) for k,v in sorted(coefs.items())])
    rows=[];checks=[]
    for mode in MODES:
        x=Trial(mode)
        checks.append(x.diagnostics())
        print(checks[-1],flush=True)
        for t in levels(mode):
            beta=coefs[(CAP,t)]
            for name,(mu,var) in zip(('ips','dr'),x.exact(beta)):
                assert abs(mu-t)<1e-9 and var>0
                rows.append(dict(mode=mode,method=name,target=t,mean=mu,variance=var,sd=var**.5))
    table('exact',rows);table('design',checks)
def coefficients():
    return {(CAP,float(r['target'])):float(r['coefficient']) for r in read('truth')}

if __name__=='__main__':
    with threadpool_limits(1):prepare()
