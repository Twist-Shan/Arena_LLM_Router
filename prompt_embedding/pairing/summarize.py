"""Monte Carlo estimates, population checks, MDE interpolation and sensitivity."""
from pair_design import OUT,PREV,RUNS,MODES,CAP,PRIMARY,REQUESTED,np,read,table
from report import limits,threshold
from scipy.stats import norm
def main():
    exact={(r['mode'],r['method'],float(r['target'])):r for r in read('exact')}
    design={r['mode']:r for r in read('design')}
    rows=[];mde=[];checks=[]
    for m in MODES:
        with np.load(OUT/f'draws_{CAP}_{m}.npz') as d:
            draws=d['draws'];targets=d['targets'];observed=float(d['mean_retained_votes'])
            assert draws.shape==(len(targets),RUNS,2,3) and int(d['boot'])==3000
            assert abs(observed-float(design[m]['expected_relevant']))<2.5
            if m=='arena':
                with np.load(PREV/'draws_5_context.npz') as orig:
                    np.testing.assert_allclose(draws,orig['draws'],rtol=0,atol=1.e-4)
        assert np.isfinite(draws).all()
        for j,method in enumerate(['ips','dr']):
            point,lo,hi=draws[:,:,j,:].transpose(2,0,1)
            assert np.all(lo<=hi)
            hits=(lo>0)|(hi<0)
            for name,test in [('two_sided',hits),('positive',lo>0)]:
                result=threshold(targets,test)
                ind=(targets==result['bracket_lo'])|(targets==result['bracket_hi'])
                v=test.mean(1)[ind]
                mde.append(dict(mode=m,method=method,criterion=name,**result,power_lo=v[0],power_hi=v[1]))
                if name=='two_sided':print(m,method,round(result['threshold'],4),v)
            for h,t in enumerate(targets):
                sample=point[h]
                mean=sample.mean()
                var=sample.var(ddof=1)
                sd=np.sqrt(var)
                coverage=((lo[h]<=t)&(t<=hi[h])).mean()
                power=hits[h].mean()
                if t==0:assert abs(power+coverage-1.)<1.e-12
                left,right=limits(hits[h])
                row=exact[(m,method,t)]
                theoretical=float(row['variance'])
                mc_z=(mean-float(row['mean']))/(theoretical/RUNS)**.5
                assert abs(mc_z)<5 and abs(var/theoretical-1)<.10
                checks.append(dict(mode=m,method=method,target=t,bias_z=mc_z,variance_ratio=var/theoretical,
                                   mean_informative=observed))
                rows.append(dict(mode=m,method=method,target=t,reps=RUNS,mean=mean,bias=mean-t,variance=var,sd=sd,
                    coverage=coverage,power=power,positive=(lo[h]>0).mean(),width=(hi[h]-lo[h]).mean(),
                    power_mc_lo=left,power_mc_hi=right,bias_mc_se=sd/np.sqrt(RUNS),
                    exact_variance=theoretical,normal_power=norm.cdf(t/np.sqrt(theoretical)-norm.ppf(.975))
                    +norm.cdf(-t/np.sqrt(theoretical)-norm.ppf(.975))))
    short=[r for r in rows if r['mode'] in PRIMARY and r['target'] in REQUESTED]
    assert len(short)==48
    table('main',short);table('grid',rows);table('mde',mde);table('checks',checks)
    print('largest absolute MC mean z, relative variance error',max(abs(r['bias_z']) for r in checks),
          max(abs(r['variance_ratio']-1.) for r in checks))
    for m in MODES:
        a=[r for r in rows if r['mode']==m and r['target']==1.]
        print(m,*[(round(r['power'],4),round(r['variance'],4),round(r['coverage'],4)) for r in a])
if __name__=='__main__':main()
