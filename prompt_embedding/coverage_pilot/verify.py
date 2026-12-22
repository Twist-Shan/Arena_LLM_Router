"""Reconstruct the direct and inferred predictions, check data alignment and held-out objectives."""
import csv
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from labels import OUT,PLAN,REPS,SIZES,aligned,normalized,read,fit,summarize,dump

def check_risk(logits,y,target):
    loss=float(-np.log(expit((2*y-1)*logits)).mean())
    np.testing.assert_allclose(loss,target,atol=1.e-10,rtol=0)
    np.testing.assert_allclose(expit(logits)+expit(-logits),1,atol=1.e-12,rtol=0)

def main():
    data,idx,rows,reps=aligned()
    ids,a,b,y,tags,x,shape,folds,_,_=data
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as stream:csvrows=list(csv.DictReader(stream))
    assert len(csvrows)==1300
    for j,row in enumerate(csvrows):
        assert (row["anonymous_id"],row["split"])==(rows[j]["id"],rows[j]["part"])
        for k in "KRMIFEGCVQ":
            n,d,p=[row[f"{v}_{k}"] for v in ("N","D","NxD")]
            if n=="?":assert p==d=="?"
            else:assert int(n)*int(d)==int(p)
    result=read(OUT/"direct.json")
    tr=folds>=0
    dev=~tr
    sample=idx>=1000
    held=(idx<0)&tr
    assert sample.sum()==324 and held.sum()==30409
    assert ((idx>=0)&tr).sum()==1047
    assert not (sample&tr).any()
    with np.load(OUT/"direct_weights.npz") as w,np.load(OUT/"direct_predictions.npz") as p:
        np.testing.assert_array_equal(ids[sample].astype("S64"),w["dev_id"])
        s=w["prior_strength"]
        err=expit(s[a[held]]-s[b[held]])-y[held]
        g=s+np.bincount(a[held],err,minlength=52)-np.bincount(b[held],err,minlength=52)
        assert abs(g).max()<.002
        for size in SIZES:
            used=(idx>=0)&(idx<size)
            assert not (held&used).any() and not (sample&used).any()
            assert used.sum()==result["n_train_votes"][str(size)]
            for name,z in reps.items():
                key=f"{name}_{size}"
                X=z[idx[sample]]
                avg,sd=w[key+"_mu"],w[key+"_scale"]
                np.testing.assert_allclose(avg,np.nanmean(z[idx[used]],axis=0))
                std=np.nan_to_num((X-avg)/sd,nan=0)
                std[:,~w[key+"_keep"]]=0
                model_scores=std@w[key+"_weight"].T+s
                ind=np.arange(sample.sum())
                logits=model_scores[ind,a[sample]]-model_scores[ind,b[sample]]
                np.testing.assert_allclose(logits,p[key],rtol=0,atol=1.e-10)
                check_risk(logits,y[sample],result["loss"][key])
        on_sample={key:p[key] for key in p.files}
    print("1300 ratings, 15 direct models verified",flush=True)
    results=read(OUT/"proxy.json")
    with np.load(OUT/"proxy_predictions.npz") as p:
        np.testing.assert_array_equal(p["dev_id"],ids[dev].astype("S64"))
        for key in ("global_bt","structure","shared"):
            check_risk(p[key],y[dev],results["loss"][key])
            on_sample[key]=p[key][sample[dev]]
        for size in PLAN["proxy_sizes"]:
            with np.load(OUT/f"proxy_{size}.npz") as w:
                eligible={r["key"] for i,r in enumerate(rows[:size]) if np.isfinite(reps["N_D"][i]).all()}
                assert set(w["anchor_id"].astype(str))==eligible and not set(ids[dev])&eligible
                q=x[dev]@w["anchor"].T
                raw=np.clip((q+q*q)/2@w["alpha"][:-1]+w["alpha"][-1],0,1)
                base=[(z[dev]-w[k+"_mean"])/w[k+"_scale"] for k,z in zip(("tags","text","shape"),(tags,x,shape))]
                wc=np.clip(np.column_stack([base[0],base[2]]),-3,3)
                u,v=np.triu_indices(wc.shape[1])
                def expanded(A):
                    mean=A[tr].mean(0)
                    scale=np.sqrt(A[tr].var(0).sum()/10)
                    return (A[dev]-mean)/scale
                whole=np.clip(np.column_stack([(z-w[k+"_mean"])/w[k+"_scale"] for k,z in (("tags",tags),("shape",shape))]),-3,3)
                gate=np.column_stack([expanded(whole),expanded(whole[:,u]*whole[:,v]),base[1]])
                for name,z in zip(REPS,np.split(raw,[10,20],axis=1)):
                    extra=(z-w[name+"_mu"])/w[name+"_scale"]
                    extra[:,~w[name+"_keep"]]=0
                    for mode in (["solo","aug","shared"] if name=="N_D" else ["solo","aug"]):
                        key=f"{mode}_{name}_{size}"
                        Z=np.column_stack([np.ones(dev.sum()),*([] if mode=="solo" else base),extra])
                        strength=Z@w[mode+"_"+name+"_coef"].T
                        if mode=="shared":
                            strength+=np.outer(gate@w[mode+"_"+name+"_gate"],w["strength"])
                        i=np.arange(dev.sum())
                        logits=strength[i,a[dev]]-strength[i,b[dev]]
                        np.testing.assert_allclose(logits,p[key],atol=1.e-9,rtol=0)
                        check_risk(logits,y[dev],results["loss"][key])
                        if size==1000:on_sample[key]=logits[sample[dev]]
    pairs=[(k+"_1000","shared") for k in REPS]+[("NxD_1000","N_1000"),("shared_N_D_1000","shared")]
    dump(OUT/"matched_300.json",summarize(ids[sample],y[sample],on_sample,pairs))
    print("21 inferred-score models independently reproduced.",flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
