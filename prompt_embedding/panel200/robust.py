"""Post-hoc checks for a rating pass with high mathematics prevalence. Retain original scores."""
from itertools import combinations
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import time
from rate import OUT,AXES,digest
from assemble import read,write
from agreement import analyze,compare,mean,SEED,REPS
from losses import arguments,panels,train_models,fit

def run():
    data,_,rows,reps=arguments()
    with np.load(OUT/"panel.npz") as p:
        s=p["scores"]
        prompts=p["ids"].tolist()
        models=p["models"].tolist()
        keys,_,_=panels(p,rows,reps["N"])
    use=np.isfinite(s).all((0,1,3))
    assert use.sum()==len(keys)
    mat=s.reshape(9,200,10)[:,:,2]
    diagnostic={"positive_math":(mat>0).sum(1).tolist(),"math_at_least_three":(mat>=3).sum(1).tolist(),
                "only_last_positive_math":int(((mat[-1]>0)&(np.nanmax(mat[:-1],0)==0)).sum())}
    excluded=s.copy()
    excluded[2,2]=np.nan
    ag=analyze(excluded,models,list(AXES))
    rng=np.random.default_rng(SEED)
    counts=np.vstack((np.ones(200),rng.multinomial(200,np.full(200,1/200),size=REPS)))
    pairs=((f"m{i+1}r{j+1}",f"m{k+1}r{l+1}",excluded[i,j],excluded[k,l])
           for i,k in combinations(range(3),2) for j in range(3) for l in range(3)
           if (i,j)!=(2,2) and (k,l)!=(2,2))
    av,_=compare(pairs,list(AXES),counts)
    diagnostic.update(pooled=ag["between_mean"],within=ag["within"]["overall"],across_all=av["overall"],
                      pooled_math=ag["between_mean"]["by_axis"]["M"]["qwk"],single_math=av["by_axis"]["M"]["qwk"])
    # The reported entry mistake is corrected only for the secondary diagnostic.
    z=s[:,:,use,:]/4
    fixed=z.copy()
    pos=np.array(prompts)[use].tolist().index("X60051")
    assert fixed[2,1,pos,3]==1.
    fixed[2,1,pos,3]=0
    def equal_without_last(z):
        return (z[0].mean(0)+z[1].mean(0)+z[2,:2].mean(0))/3
    targets={"omit_c3":z.reshape(9,len(keys),10)[:-1].mean(0),
             "omit_c3_equal_judge":equal_without_last(z),"omit_c3_fix_c2_equal_judge":equal_without_last(fixed),
             "fix_c2_only":fixed.mean((0,1)), "median9":np.median(z,axis=(0,1))}
    for i,j in combinations(range(3),2):
        targets[f"pair{i+1}{j+1}"]=z[[i,j]].mean((0,1))
    pred,w=train_models(data,keys,targets)
    np.savez(OUT/"sensitivity_weights.npz",**w)
    np.savez(OUT/"sensitivity_predictions.npz",**pred)
    for _ in range(150):
        if (OUT/"loss.json").exists(): break
        time.sleep(3)
    assert read(OUT/"loss.json")["panel_sha256"]==digest(OUT/"panel.npz")
    dev=data[7]<0
    ids,y=data[0][dev],data[3][dev]
    with np.load(OUT/"loss_predictions.npz") as p:
        np.testing.assert_array_equal(p["dev_id"],ids.astype("S64"))
        risk={k:fit.nll(y,v) for k,v in dict(**{k:p[k] for k in p.files if k!="dev_id"},**{k:v for k,v in pred.items() if k!="shared"}).items()}
    singles=[f"m{i}_r{j}" for i in (1,2,3) for j in (1,2,3)]
    risk["single9"]=np.mean([risk[k] for k in singles],0)
    risk["single8"]=np.mean([risk[k] for k in singles[:-1]],0)
    risk["single8_equal_judge"]=np.mean([risk["m1_r1"],risk["m1_r2"],risk["m1_r3"],risk["m2_r1"],risk["m2_r2"],risk["m2_r3"],
                                         risk["m3_r1"]*1.5,risk["m3_r2"]*1.5],0)*(8/9)
    pairs=[("omit_c3","single8"),("omit_c3_equal_judge","single8_equal_judge"),
           ("omit_c3_fix_c2_equal_judge","omit_c3_equal_judge"),("median9","single9")]
    for k in targets:
        pairs.extend([(k,"shared"),(k,"all_mean")])
    for i,j in combinations(range(1,4),2):
        label=f"pair{i}{j}"
        risk["single_"+label]=np.mean([risk[k] for k in singles if int(k[1]) in (i,j)],0)
        pairs.append((label,"single_"+label))
    X=np.column_stack([risk[k]-risk[l] for k,l in pairs])
    ci=fit.paired_intervals(ids,X)
    contrasts={k+" minus "+l:{"delta":float(X[:,i].mean()),"ci":ci[:,i].tolist()} for i,(k,l) in enumerate(pairs)}
    write(OUT/"sensitivity.json",dict(loss={k:float(v.mean()) for k,v in risk.items()},deltas=contrasts,agreement=diagnostic))
    print(contrasts["omit_c3 minus single8"],flush=True)
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
