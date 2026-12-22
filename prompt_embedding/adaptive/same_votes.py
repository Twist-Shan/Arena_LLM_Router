"""Replay the same predictable allocation and outcomes, evaluate the other estimator too."""
from experiment import Frame,torch,threadpool_limits,METHODS,REQUESTED,run_arm
from basis import OUT,write,np,SEED,REPS
from summary import load,Z
def run():
    f=Frame()
    table=[]
    for t in [1.,0.,.5,2.,3.,5.]:
        for optimize in METHODS:
            other='ips' if optimize=='dr' else 'dr'
            paths=[('',REPS,SEED)]
            if t==1:paths.append(('extra_',90000,6599))
            for pref,n,seed in paths:
                run_arm(f,t,other,'adaptive',reps=n,seed=seed,prefix_name='cross_'+pref,sample_for=optimize)
                with np.load(OUT/f'cross_{pref}adaptive_{other}_{t:g}.npz') as new, np.load(
                        OUT/f'{pref}adaptive_{optimize}_{t:g}.npz') as own:
                    assert int(own['seed'])==int(new['seed'])==seed
                    np.testing.assert_allclose(new['trace'],own['trace'],rtol=0,atol=1.e-10)
            for method in [optimize,other]:
                samples=(load(t,method,'adaptive') if method==optimize else np.vstack([
                    np.load(OUT/f'cross_{pref}adaptive_{method}_{t:g}.npz')['sample'] for pref,_,_ in paths]))
                v,s,q=samples[:,:3].T
                base=load(t,method,'disagreement')
                diff=100*((abs(v)>Z*np.sqrt(s)).astype(float)-(abs(base[:,0])>Z*np.sqrt(base[:,1])))
                assert abs(v.mean()-t)<5*np.sqrt(q.mean()/len(v)) and abs(v.var()/q.mean()-1)<.1
                table.append(dict(target=t,design_for=optimize,method=method,n=len(v),
                    variance=q.mean(),sample_variance=v.var(ddof=1),power=(abs(v)>Z*np.sqrt(s)).mean(),
                    coverage=(abs(v-t)<=Z*np.sqrt(s)).mean(),bias=v.mean()-t,
                    variance_change_pct=100*(q.mean()/base[:,2].mean()-1),
                    power_diff_pp=diff.mean(),power_mc_se_pp=diff.std(ddof=1)/np.sqrt(len(diff))))
    write('same_votes',table)
if __name__=='__main__':
    with threadpool_limits(1),torch.inference_mode():run()
