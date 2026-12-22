"""Replay saved models on the exact development votes and audit exported labels."""
import csv
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from common import OUT, PRIOR, SIZES, REPS, AXES, PLAN, arguments, fit, read, dump, grouped, solve

def close(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-9, rtol=0)

def check_risk(p, result, y, new):
    for name, mask in (("all",np.ones_like(new)),("new",new),("previous",~new)):
        assert set(result[name]["loss"]) == set(p.files)
        for k in p.files:
            z = p[k][mask]
            assert np.isfinite(z).all()
            close(-np.log(expit((2*y[mask]-1)*z)).mean(), result[name]["loss"][k])
            close(expit(z)+expit(-z), 1)

def transform(raw, w, prefix):
    x = np.nan_to_num((raw-w[prefix+"_mu"])/w[prefix+"_scale"])
    x[:,~w[prefix+"_keep"]] = 0
    return x

def main():
    data,idx,rows,reps = arguments()
    ids,a,b,y,tags,x,shape,folds,_,_ = data
    tr = folds>=0
    dev = ~tr
    new = idx[dev]>=5300
    held = idx<0
    assert tr.sum()==31456 and not (held & dev).any()
    with (OUT/"scores.csv").open(encoding="utf-8-sig") as stream:
        csvrows = list(csv.DictReader(stream))
    assert len(csvrows)==8610
    with np.load(OUT/"embeddings.npz") as v:
        np.testing.assert_array_equal(v["ids"],[r["id"] for r in rows])
        for name in REPS: close(reps[name],v[name])
    for j,row in enumerate(csvrows):
        assert (row["anonymous_id"],row["split"])==(rows[j]["id"],rows[j]["part"])
        for i,k in enumerate(AXES):
            n,d,p = [row[f"{v}_{k}"] for v in ("N","D","NxD")]
            if n=="?":
                assert p==d=="?" and np.isnan(reps["N_D"][j,i])
            else:
                assert int(n)*int(d)==int(p)
                assert int(n)==4*reps["N"][j,i] and int(d)==4*reps["N_D"][j,i+10]
                assert int(p)==16*reps["NxD"][j,i]
    print("Validated 8610 scores and embeddings",flush=True)
    direct = read(OUT/"direct.json")
    with np.load(OUT/"direct_weights.npz") as w, np.load(OUT/"direct_predictions.npz") as p:
        np.testing.assert_array_equal(ids[dev].astype("S64"),w["dev_keys"])
        s = w["global_strength"]
        err = expit(s[a[held]]-s[b[held]])-y[held]
        grad = s+np.bincount(a[held],err,minlength=52)-np.bincount(b[held],err,minlength=52)
        assert abs(grad).max()<.002
        close(p["global"],s[a[dev]]-s[b[dev]])
        for n in SIZES:
            use = (idx>=0)&(idx<n)
            assert use.sum()==direct["train_votes"][str(n)] and not (use&(held|dev)).any()
            for key,raw in reps.items():
                for pref,offset in (("","global"),("resid_","shared")):
                    if pref and n not in (1000,5000): continue
                    name = f"{pref}{key}_{n}"
                    close(w[name+"_mu"],np.nanmean(raw[idx[use]],axis=0))
                    z = transform(raw[idx[dev]],w,name)
                    model = z@w[name+"_w"].T
                    i = np.arange(len(z))
                    close(p[offset]+model[i,a[dev]]-model[i,b[dev]],p[name])
        check_risk(p,direct,y[dev],new)
        extra = {k:p[k] for k in p.files if k.endswith("_5000") or k=="shared"}
    print("Replayed 21 direct fits, 6 residual fits and all direct losses",flush=True)
    proxy = read(OUT/"proxy.json")
    with np.load(OUT/"proxy_weights.npz") as w, np.load(OUT/"proxy_predictions.npz") as p:
        check_risk(p,proxy,y[dev],new)
        match_weights = {"global_strength": s}
        with np.load(PRIOR/"proxy_predictions.npz") as old:
            np.testing.assert_array_equal(old["dev_id"],ids[dev].astype("S64"))
            extra["shared_N_D_500"] = old["shared_N_D_500"]
            for k in old.files:
                if k.endswith("_1000"): close(old[k],p[k])
        for k in REPS:
            close(p["direct_"+k+"_5000"],extra[k+"_5000"])
            extra["shared_"+k+"_5000"] = p["shared_"+k+"_5000"]
        close(extra["shared"],p["shared"])
        for n in (1000,5000):
            with np.load(OUT/f"kernel_{n}.npz") as kernel, np.load(OUT/f"estimated_{n}.npz") as cached:
                eligible={r["key"] for i,r in enumerate(rows[:n]) if np.isfinite(reps["N_D"][i]).all()}
                assert set(kernel["anchor_id"].astype(str))==eligible and not set(ids[dev])&eligible
                alpha = kernel["alpha"]
                anchor = kernel["anchor"]
                raw=[]
                for batch in np.array_split(x[dev],8):
                    q=batch@anchor.T
                    raw.append(np.clip((q+q*q)/2@alpha[:-1]+alpha[-1],0,1))
                raw=np.vstack(raw)
                close(raw,cached["features"][dev])
                use = (idx>=0)&(idx<n)
                for k,block in zip(REPS,np.split(cached["features"],[10,20],axis=1)):
                    key = f"matched_{k}_{n}"
                    rebuilt,params = solve(a,b,y,s[a]-s[b],use,dev,block,PLAN["ridge"])
                    close(rebuilt,p[key])
                    for suf,v in zip(("mu","scale","keep","w"),params):
                        match_weights[key+"_"+suf] = v
        np.savez(OUT/"matched_weights.npz",**match_weights)
        def normalize(v,block=False):
            scale = np.sqrt(v[tr].var(0).sum()/10.) if block else np.maximum(v[tr].std(0),1.e-6)*np.sqrt(v.shape[1]/10.)
            return (v-v[tr].mean(0))/scale
        t,txt,sh = normalize(tags),normalize(x,True),normalize(shape)
        narrow=np.clip(np.column_stack([t,sh]),-3,3)
        u,v=np.triu_indices(narrow.shape[1])
        gate=np.column_stack([normalize(narrow,True)[dev], normalize(narrow[:,u]*narrow[:,v],True)[dev],txt[dev]])
        for k,mat in zip(REPS,np.split(raw,[10,20],axis=1)):
            z=transform(mat,w,k)
            for mode in ("solo","aug","shared"):
                name=f"{mode}_{k}_5000"
                base=[] if mode=="solo" else [t[dev],txt[dev],sh[dev]]
                scores=np.column_stack([np.ones(len(z)),*base,z])@w[name+"_coef"].T
                if mode=="shared": scores+=np.outer(gate@w[name+"_gate"],w["strength"])
                i=np.arange(len(z))
                close(scores[i,a[dev]]-scores[i,b[dev]],p[name])
    pairs=[("shared_"+k+"_5000","shared_N_D_500") for k in REPS]
    pairs+=[("resid_"+k+"_5000","shared_"+k+"_5000") for k in REPS]
    pairs+=[("shared_N_D_5000","shared_NxD_5000"),("shared_N_D_500","shared")]
    dump(OUT/"additional.json",grouped(ids[dev],y[dev],extra,pairs,new))
    print("Replayed both kernel predictions, 6 matched fits, 9 full-data models and all proxy losses",flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1): main()
