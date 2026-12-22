"""Calibrate exact finite-panel policy gains and independently compute estimator moments."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from design_power import OUT,PREV,I,J,M,N,table
REQUESTED=[0.,.5,1.,2.,3.,5.]
GRID=sorted(set(REQUESTED+[1.5,3.5,4.,6.]+list(np.arange(2.,6.01,.25))))
SEED_SIM=47117
MODES=('context','replay','pooled')
class Design:
    def __init__(self,cap):
        self.cap=cap
        with np.load(OUT/f'policy_{cap}.npz') as f:
            self.delta=f['delta'];self.B=f['B']
            self.score=f['score']
            self.low=int(f['low']);self.high=int(f['high'])
            fold=f['fold']
        with np.load(OUT/'panel.npz') as f:
            z=dict(f)
        self.g=g=z['group']
        self.n=len(g)
        np.testing.assert_array_equal(fold[g],z['fold'])
        self.weight=z['weight']
        self.c=self.delta[g]*self.weight*(100/N)
        s=np.zeros(M)
        s[self.high],s[self.low]=1.,-1.
        keep=(s[I]!=0)|(s[J]!=0)
        assert keep.sum()==2*M-3
        self.keep=np.flatnonzero(keep)
        a,b=I[keep],J[keep]
        self.ca=s[a];self.cb=s[b];self.slope=self.ca-self.cb
        self.logit=z['full'][:,a]-z['full'][:,b]
        self.direction=self.score[g,None]*self.slope[None,:]
        self.r=expit(z['plain'][:,a]-z['plain'][:,b])
        self.direct=(self.r*self.slope+self.cb).sum(1)/(M-1)
        self.group_direct=np.bincount(g,self.direct*self.weight,minlength=N)
        self.e=z['e'][:,keep].copy()
        self.pooled=z['pooled'][:,keep].copy()
        self.actual=(z['actual'][:,None]==self.keep).astype(float)
        self.ref_gain=float(self.c@self.direct)
        assert (self.e.sum(1)<1).all() and np.all(self.e>0)
        self.baseline=self.gain(0.)
    def probabilities(self,coef):
        return expit(self.logit+coef*self.direction)
    def gain(self,coef):
        # Integrate over every model and every uniform opponent, without propensity weights.
        win_gap=(self.probabilities(coef)*self.slope+self.cb).sum(1)/(M-1)
        return self.c@win_gap
    def calibrate(self,target):
        b=brentq(lambda t:self.gain(t)-target,-4.,10.,xtol=2e-13)
        assert abs(self.gain(b)-target)<1.e-9
        return b
    def moments(self,coef,mode):
        # Exact expectation/variance conditional on prompts for both estimators.
        p=self.probabilities(coef)
        draw=self.actual if mode=='replay' else self.e
        den=(M-1)*(self.pooled if mode=='pooled' else self.e)
        out=[]
        for method in ['ips','dr']:
            if method=='ips':
                y1=self.ca/den
                y0=self.cb/den
                plug=0.
            else:
                y1=self.slope*(1-self.r)/den
                y0=-self.slope*self.r/den
                plug=self.ref_gain
            mean=(draw*(p*y1+(1-p)*y0)).sum(1)
            var=(draw*(p*y1*y1+(1-p)*y0*y0)).sum(1)-mean**2
            assert var.min()>-1.e-10
            expectation=self.c@mean+plug
            variance=(self.c**2)@var
            out.append((float(expectation),float(variance)))
        return out
    def check(self):
        # Reproduce the previous real-vote bootstrap including all fractional/tied assignments.
        with np.load(PREV/'contributions.npz') as f:
            h=np.flatnonzero(f['grid']==self.cap)[0]
            diff=np.stack([f[k][h,1]-f[k][h,0] for k in ['ips','dr']])
        assert abs(self.delta).min()>1e-10
        with np.load(PREV/'bootstrap.npz') as f:
            sample=f['samples'][:,:,:,h]
        ref=100*(sample[:,:,1]-sample[:,:,0])
        reproduced=self.B@(diff/self.delta).T*(100/N)
        np.testing.assert_allclose(reproduced,ref,atol=3e-6,rtol=0)
        print('cap',self.cap,'bootstrap max error',abs(reproduced-ref).max(),
              'previous predictions',self.ref_gain,'DGP origin',self.baseline,flush=True)

def analyze():
    rows=[]
    for cap in [5,1,10]:
        panel=Design(cap)
        panel.check()
        for target in (GRID if cap==5 else REQUESTED):
            b=panel.calibrate(target)
            for mode in (MODES if cap==5 else MODES[:1]):
                for method,(mu,v) in zip(['ips','dr'],panel.moments(b,mode)):
                    if mode=='context':assert abs(mu-target)<1.e-9
                    sd=np.sqrt(v)
                    rows.append(dict(cap=cap,scenario=mode,target=target,method=method,coefficient=b,
                           true_gain=panel.gain(b),exact_mean=mu,exact_bias=mu-target,
                           exact_variance=v,exact_sd=sd,normal_power=norm.cdf(mu/sd-norm.ppf(.975))+
                           norm.cdf(-mu/sd-norm.ppf(.975))))
                    if target in [0.,2.,5.] and mode=='context':
                        print(cap,method,target,'coefficient, SD, power',*[round(v,4) for v in (b,sd,rows[-1]['normal_power'])],flush=True)
    table('exact',rows)
if __name__=='__main__':
    with threadpool_limits(1):analyze()
