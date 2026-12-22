"""Summarize policy-specific designs, paired power contrasts and oracle lower bounds."""
from basis import OUT,LAST,REQUESTED,METHODS,RULES,read,write,REPS,ROUNDS,np,Frame,threadpool_limits
from scipy.stats import norm
import csv
Z=norm.ppf(.975)
def load(t,m,rule,include=True):
    name=f'{rule}_{m}_{t:g}.npz'
    panels=[]
    for pref in (['','extra_'] if include and t==1 else ['']):
        with np.load(OUT/(pref+name)) as f:
            a=f['sample']
            assert int(f['sizes'].sum())==9362 and len(a)==(90000 if pref else REPS)
            panels.append(a)
    return np.vstack(panels)
def cross(f):
    rows=[]
    for t in REQUESTED:
        p=f.probabilities(t)
        benchmark={}
        for method in METHODS:
            mu,h=f.moments(method,p)
            benchmark[method]=f.variance(mu,h,f.base)
        for label in ('plugin','oracle'):
            design_p=f.m if label=='plugin' else p
            q1=f.policy('ips',label,p if label=='oracle' else None)
            q2=f.policy('dr',label,p if label=='oracle' else None)
            # An illustrative shared design, minimizing Var(IPS) + 3 Var(DR).
            u=f.second('ips',design_p)
            v=f.second('dr',design_p)
            shared=f.norm(abs(f.c)*np.sqrt(u+3.*v))
            for name,q in [('ips',q1),('dr',q2),('shared',shared)]:
                for method in METHODS:
                    mu,h=f.moments(method,p)
                    var=f.variance(mu,h,q)
                    rows.append(dict(target=t,rule=label,design_for=name,method=method,variance=var,
                         reduction_pct=100*(1-var/benchmark[method])))
    write('shared',rows)
def summarize(extra=True):
    analytic={(float(r['target']),r['method'],r['rule']):float(r['variance']) for r in read('analytic')}
    with (LAST/'main.csv').open() as f:
        previous={(float(r['target']),r['method']):float(r['power']) for r in csv.DictReader(f)
            if r['mode']=='disagreement'}
    rows=[];pairs=[];batch=[];audit=[]
    for t in REQUESTED:
        for m in METHODS:
            controls={};variances={}
            lower=analytic[t,m,'oracle']
            baseline=analytic[t,m,'disagreement']
            for rule in RULES:
                a=load(t,m,rule,extra)
                n=len(a)
                point,se2,qv=a[:,:3].T
                sd=np.sqrt(se2)
                hit=abs(point)>Z*sd
                controls[rule]=hit.astype(float)
                variances[rule]=qv
                mcvar=point.var(ddof=1)
                assert np.isfinite(a).all() and (se2>0).all()
                np.testing.assert_allclose(qv,a[:,3:].sum(1),rtol=1e-12)
                if rule!='adaptive':np.testing.assert_allclose(qv,analytic[t,m,rule],rtol=1e-11)
                else:assert qv.min()>=analytic[t,m,'group_oracle']-1.e-10
                avg=qv.mean()
                bias=point.mean()-t
                power=hit.mean()
                coverage=(abs(point-t)<=Z*sd).mean()
                if t==0:assert abs(1-coverage-power)<1e-12
                row=dict(target=t,method=m,rule=rule,n=n,mean=point.mean(),bias=bias,variance=avg,
                    variance_mc_se=qv.std(ddof=1)/np.sqrt(n),sample_variance=mcvar,avg_squared_se=se2.mean(),
                    var_reduction_pct=100*(1-avg/baseline),power=power,positive=(point>Z*sd).mean(),
                    power_mc_se=np.sqrt(power*(1-power)/n),coverage=coverage,normal_approx=norm.cdf(t/np.sqrt(avg)-Z)
                              +norm.cdf(-t/np.sqrt(avg)-Z),gap_to_oracle_pct=100*(avg/lower-1),
                    previous_bootstrap_power=previous[t,m] if rule=='disagreement' else '')
                rows.append(row)
                audit.append(dict(target=t,method=m,rule=rule,mean_z=bias/np.sqrt(avg/n),var_ratio=mcvar/avg,
                                  se_ratio=se2.mean()/avg))
                if rule=='adaptive':
                    for s in range(ROUNDS):
                        batch.append(dict(target=t,method=m,wave=s+1,mean_contribution=a[:,3+s].mean()))
            for left,right in [('adaptive','disagreement'),('plugin','disagreement'),('oracle','disagreement'),
                               ('adaptive','plugin'),('oracle','adaptive')]:
                d=(controls[left]-controls[right])*100
                center=d.mean()
                w=Z*d.std(ddof=1)/np.sqrt(len(d))
                pairs.append(dict(target=t,method=m,left=left,right=right,n=len(d),power_diff_pp=center,
                 mc_low=center-w,mc_high=center+w,variance_change_pct=100*(variances[left].mean()/variances[right].mean()-1)))
    print('max abs mean z, max relative variance, max SE2 discrepancy',
        max(abs(r['mean_z']) for r in audit),max(abs(r['var_ratio']-1) for r in audit),
        max(abs(r['se_ratio']-1) for r in audit))
    assert all(abs(r['mean_z'])<5 and abs(r['var_ratio']-1)<.09 for r in audit)
    prefix='' if extra else 'initial_'
    for key,data in [('results',rows),('contrasts',pairs),('stages',batch),('diagnostics',audit)]:
        write(prefix+key,data)
    for r in rows:
        if r['target']==1:print(r['method'],r['rule'],*[round(r[k],6) for k in ['variance','sample_variance','power','coverage']])
    for r in pairs:
        if r['target']==1 and r['left']=='adaptive':print(r)
if __name__=='__main__':
    with threadpool_limits(1):
        cross(Frame())
        summarize(False)
        summarize(True)
