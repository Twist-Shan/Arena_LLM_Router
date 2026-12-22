"""Direct grouped leave-one-prompt-out comparison plus a separate model-based transfer check."""
import sys
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from itertools import combinations
from aggregate import inputs,OUT,ROOT,HERE,NAMES,dump,read
sys.path.insert(0,str(ROOT/"logloss_pilot"))
import fit

PLAN=read(HERE/"plan.json")
assert PLAN["representations"]==list(NAMES) and fit.BOOT==3000 and PLAN["seed"]==5741

def normalized(raw,tr):
    # Impute in representation space so a missing coordinate has zero effect.
    mu=np.nanmean(raw[tr],axis=0)
    z=np.where(np.isnan(raw),mu,raw)-mu
    sd=z[tr].std(0)
    keep=sd>1.e-9
    scale=np.where(keep,sd*np.sqrt(keep.sum()/10),1.)
    z[:,~keep]=0
    z=z/scale
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z[tr].var(0).sum(),10,atol=1e-7)
    return z,mu,scale,keep

def describe(ids,y,preds):
    labels=list(preds)
    pairs=list(combinations(labels,2))
    risk={k:fit.nll(y,v) for k,v in preds.items()}
    dif=np.column_stack([risk[new]-risk[old] for old,new in pairs])
    ci=fit.paired_intervals(ids,dif)
    assert np.isfinite(dif).all()
    group,g=np.unique(ids,return_inverse=True)
    return dict(n_prompts=len(group),n_votes=len(y),loss={k:float(r.mean()) for k,r in risk.items()},
                prompt_equal_loss={k:float((np.bincount(g,weights=v)/np.bincount(g)).mean()) for k,v in risk.items()},
                deltas={new+" minus "+old:dict(mean=float(dif[:,j].mean()),ci=ci[:,j].tolist())
                        for j,(old,new) in enumerate(pairs)})

def direct(data,ids,keys,reps):
    pid,a,b,y,_,_,_,folds,_,_=data
    use=np.isin(pid,list(keys.values()))
    external=(folds>=0)&~use
    assert use.sum()==105 and external.sum()==31351 and (folds[use]>=0).all()
    assert not set(pid[external])&set(pid[use])
    T,diag,_=fit.design((),{},a,b,external)
    strengths=fit.ridge(T,diag,np.ones(len(diag)),y[external],np.zeros(len(diag)))
    lookup={keys[key]:i for i,key in enumerate(ids)}
    pos=np.array([lookup[k] for k in pid[use]])
    names=np.array(ids)[pos]
    a,b,y=a[use],b[use],y[use]
    models=len(strengths)
    assert len(np.unique(names))==100 and models==52
    contrast=np.eye(models)[a]-np.eye(models)[b]
    prior=strengths[a]-strengths[b]
    penalties=[PLAN["direct_lambda"],*PLAN["other_lambdas"]]
    full={lam:{"global":prior.copy(),**{k:np.full(len(y),np.nan) for k in NAMES}} for lam in penalties}
    pure={k:np.full(len(y),np.nan) for k in ("global",*NAMES)}
    unseen=0
    for key in ids:
        target=names==key
        tr=~target
        assert target.sum()>0 and len(set(names[tr]))==99
        in_fold=set(a[tr])|set(b[tr])
        unseen+=sum(i not in in_fold or j not in in_fold for i,j in zip(a[target],b[target]))
        def logits(z,lam,external_prior):
            # Fixed outside strength or a unit-ridge intercept trained on the other 99 questions.
            if external_prior:
                offset=prior
                pen=np.full(z.shape[1],float(lam))
            else:
                offset=np.zeros(len(y))
                pen=np.r_[1.,np.full(z.shape[1],float(lam))]
                z=np.column_stack([np.ones(len(y)),z])
            X=(contrast[:,:,None]*z[:,None,:]).reshape(len(y),-1)
            reg=np.tile(pen,models)
            X=X/np.sqrt(reg)
            tx=X[tr]
            ty=y[tr]
            t0=offset[tr]
            def obj(w):
                pred=t0+tx@w
                return fit.nll(ty,pred).sum()+.5*w@w, tx.T@(expit(pred)-ty)+w
            res=minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",
                         options=dict(ftol=1e-13,gtol=1.e-8,maxiter=400))
            if not res.success:raise RuntimeError(res.message)
            return offset[target]+X[target]@res.x
        pure["global"][target]=logits(np.zeros((len(y),0)),1,False)
        for k,raw in reps.items():
            z=normalized(raw[pos],tr)[0]
            for lam in penalties:full[lam][k][target]=logits(z,lam,True)
            pure[k][target]=logits(z,penalties[0],False)
    assert len(set(names))==100
    save=dict(prompt_ids=names,y=y,a=a,b=b,external_s=strengths)
    for lam,arm in full.items():save.update({f"prior_{lam}_{k}":v for k,v in arm.items()})
    save.update({"pure_"+k:v for k,v in pure.items()})
    np.savez(OUT/"direct_oof.npz",**save)
    result=dict(external_train=int(external.sum()),observed_models=len(set(a)|set(b)),
                unseen_model_votes_when_fitting_from_scratch=unseen,penalty=penalties[0],
                main=describe(names,y,full[penalties[0]]),only100=describe(names,y,pure),
                robustness={str(lam):describe(names,y,full[lam]) for lam in penalties[1:]},
                complete_only=describe(names[names!="P009"],y[names!="P009"],
                                       {k:v[names!="P009"] for k,v in full[penalties[0]].items()}))
    dump(OUT/"direct.json",result)
    print("Direct",result["main"],"only 100",result["only100"]["loss"],flush=True)
    return result

def transfer(data,ids,keys,reps):
    pid,a,b,y,tags,x,shape,folds,orig,_=data
    tr=folds>=0
    dev=~tr
    assert not set(keys.values())&set(pid[dev])
    complete=np.isfinite(reps["N"]).all(1)
    stack=np.column_stack(list(reps.values()))
    teacher={keys[k]:stack[j] for j,k in enumerate(ids) if complete[j]}
    assert set(teacher)==set(orig) and len(teacher)==99
    for k in teacher:np.testing.assert_array_equal(teacher[k][:10],orig[k])
    proxy,meta=fit.student(pid,x,tr,teacher)
    blocks,meta0=fit.blocks(data,tr)
    np.testing.assert_allclose(normalized(proxy[:,:10],tr)[0],blocks["ten"],atol=1.e-8)
    np.testing.assert_allclose(proxy[:,:10],proxy[:,20:30],atol=1.e-10)
    params={**meta, **{k:v for k,v in meta0.items() if k.endswith(("_scale","_mean")) and not k.startswith("ten")}}
    with np.load(fit.OUT/"predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"],pid.astype("S64"))
        np.testing.assert_array_equal(f["folds"],folds)
        prior=f["dev_logits"][:,list(fit.SETTINGS).index("plus_structure")]
        check=f["dev_logits"][:,list(fit.SETTINGS).index("plus_both")]
    T,d0,_=fit.design((),{},a,b,tr)
    s=fit.ridge(T,d0,np.ones(len(d0)),y[tr],np.zeros(len(d0)))
    params["strength"]=s
    solo={"global":s[a[dev]]-s[b[dev]]}
    augmented={"structure":prior}
    blocks.pop("ten")
    for k,val in zip(NAMES,np.split(proxy,[10,20],axis=1)):
        z,mu,scale,keep=normalized(val,tr)
        params.update({k+"_mean":mu,k+"_scale":scale,k+"_keep":keep})
        for add in (False,True):
            features={**(blocks if add else {}),"embedding":z}
            reg={"tags":300,"text":300,"shape":500,"embedding":PLAN["proxy_lambda"]}
            U,diag,d=fit.design(tuple(features),features,a,b,tr)
            V,_,_=fit.design(tuple(features),features,a,b,dev)
            reg0=np.concatenate([[1.]]+[np.full(v.shape[1],reg[name]) for name,v in features.items()])
            penalty=np.tile(reg0,len(s))
            w=fit.ridge(U,diag,penalty,y[tr],np.zeros(len(penalty)))
            params[("aug_" if add else "solo_")+k]=w.reshape(len(s),d)
            (augmented if add else solo)[k]=V@w
            del U,V
    np.testing.assert_allclose(augmented["N"],check,rtol=0,atol=2.e-4)
    np.savez(OUT/"proxy_weights.npz",**params)
    np.savez(OUT/"proxy_dev.npz",keys=pid[dev].astype("S64"),**{"solo_"+k:v for k,v in solo.items()},
             **{"aug_"+k:v for k,v in augmented.items()})
    result=dict(anchors=len(teacher),n_train=int(tr.sum()),solo=describe(pid[dev],y[dev],solo),
                augmented=describe(pid[dev],y[dev],augmented))
    dump(OUT/"proxy.json",result)
    print("Transfer",result["solo"]["loss"],result["augmented"]["loss"],flush=True)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--direct-only",action="store_true")
    args=ap.parse_args()
    ids,keys,_,_,_,reps,hashes=inputs()
    assert hashes==read(OUT/"labels.json")["hashes"]
    data=fit.load_data()
    direct(data,ids,keys,reps)
    if not args.direct_only:transfer(data,ids,keys,reps)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
