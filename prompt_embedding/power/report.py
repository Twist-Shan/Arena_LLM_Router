"""Summarize Monte Carlo performance. All estimates in pp, variances in pp squared."""
import csv
import numpy as np
from scipy.stats import norm
from truth import OUT, REQUESTED, N, table

def csvrows(file):
    with (OUT/(file+'.csv')).open() as f:return list(csv.DictReader(f))

def limits(x):
    n=len(x);p=x.mean()
    z=norm.ppf(.975)
    c=(p+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return c-w,c+w

def threshold(levels,hit,seed=7907):
    # Local interpolation and paired MC resampling. The bracket comes from the full run.
    p=hit.mean(1)
    j=np.flatnonzero(p>=.8)[0]
    assert j>0 and p[j-1]<.8
    def interp(pr):
        return levels[j-1]+(.8-pr[0])/(pr[1]-pr[0])*(levels[j]-levels[j-1])
    est=interp(p[j-1:j+1])
    rng=np.random.default_rng(seed)
    a,b=hit[j-1:j+1]
    # Each trial belongs to one of the four possible pairs of rejection indicators.
    f=np.bincount(2*a.astype(int)+b,minlength=4)
    s=rng.multinomial(len(a),f/len(a),5000)/len(a)
    curves=s[:,[2,1]].T+s[:,3]
    arr=interp(curves[:,curves[1]>curves[0]])
    return dict(threshold=est,bracket_lo=levels[j-1],bracket_hi=levels[j],
        mc_lo=np.quantile(arr,.025),mc_hi=np.quantile(arr,.975))

def main():
    ref={(int(r['cap']),r['scenario'],r['method'],float(r['target'])):r for r in csvrows('exact')}
    rows=[];mde=[];planning=[];diagnostics=[]
    for path in sorted(OUT.glob('draws_*.npz')):
        with np.load(path) as f:
            mode=str(f['scenario'])
            cap=int(f['cap'])
            targets=f['targets']
            out=f['draws']
            exposure=float(f['mean_retained_votes'])
            assert int(f['boot'])==3000
        assert np.isfinite(out).all() and out.shape[2:]==(2,3)
        for j,method in enumerate(['ips','dr']):
            values,low,high=out[:,:,j,:].transpose(2,0,1)
            assert (high>=low).all()
            hit=(low>0)|(high<0)
            positive=low>0
            n=hit.shape[1]
            if cap==5 and mode in ['context','refit']:
                for name,k in [('two_sided',hit),('positive',positive)]:
                    mde.append(dict(scenario=mode,method=method,criterion=name,reps=n,**threshold(targets,k)))
            for h,t in enumerate(targets):
                v=values[h]
                var=v.var(ddof=1)
                cover=(low[h]<=t)&(high[h]>=t)
                test=hit[h]
                if t==0:assert np.array_equal(test,~cover)
                left,right=limits(test)
                row=dict(cap=cap,scenario=mode,target=t,method=method,reps=n,mean=v.mean(),bias=v.mean()-t,
                  variance=var,sd=np.sqrt(var),coverage=cover.mean(),power=test.mean(),positive=positive[h].mean(),
                  mean_width=(high[h]-low[h]).mean(),mc_bias_se=np.sqrt(var/n),mc_power_lo=left,mc_power_hi=right,
                  mean_relevant_ballots=exposure)
                rows.append(row)
                if mode!='refit':
                    r=ref[(cap,mode,method,t)]
                    mu=float(r['exact_mean']);sigma2=float(r['exact_variance'])
                    mean_z=(v.mean()-mu)/np.sqrt(sigma2/n)
                    var_ratio=var/sigma2
                    diagnostics.append(dict(cap=cap,scenario=mode,target=t,method=method,
                        mean_z=mean_z,var_ratio=var_ratio))
                    assert abs(mean_z)<5 and .88<var_ratio<1.12
                    if cap==5 and mode=='context' and t in REQUESTED and t>0:
                        z=norm.ppf(.975)+norm.ppf(.8)
                        scale=z*z*sigma2/t**2
                        planning.append(dict(method=method,target=t,ratio=scale,prompts=int(np.ceil(N*scale)),
                            ballots=int(np.ceil(9362*scale))))
        if mode=='replay':
            dif=out[:,:,0,0]-out[:,:,1,0]
            assert np.ptp(dif)<.0001
            print('Constant replay gap',dif.mean())
    table('summary',rows)
    table('main',[r for r in rows if r['cap']==5 and r['scenario']=='context' and r['target'] in REQUESTED])
    table('mde',mde);table('planning',planning);table('validation',diagnostics)
    print('Maximum absolute mean z and variance discrepancy',
          max(abs(d['mean_z']) for d in diagnostics),max(abs(d['var_ratio']-1) for d in diagnostics))
    for r in mde:print(r)
if __name__=='__main__':main()
