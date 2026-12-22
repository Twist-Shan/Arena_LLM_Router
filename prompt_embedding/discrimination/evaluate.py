"""Development comparison after calibration and regularization selection on training data."""
import csv, json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from features import e,OUT,PLAN,source,SRC
from scale import get,rate,design,training
from base import file

PAIRS=[("prompt","current"),("prompt","constant"),("constant","current"),
       ("current","plain"),("plain_prompt","plain"),("plain_prompt","plain_constant"),
       ("plain_constant","plain"),("prompt","plain_prompt")]

def predictions(data):
    meta=e.read(OUT/"choice.json")
    assert meta["plan"]==PLAN and meta["bases"]==[e.sha(file(k)) for k in range(5)]
    choice=meta["training_choices"]
    raw,scores,folds,y=training(data)
    ix,x,current,plain=get(data,-1)
    logits={"current":current,"plain":plain}
    mult={}
    with np.load(OUT/"calibration.npz") as f:
        np.testing.assert_array_equal(f["folds"],folds)
        np.testing.assert_allclose(raw.mean(0),f["mean"],rtol=0,atol=1e-10)
        z=(x-f["mean"])/f["sd"]
        for b,u in scores.items():
            np.testing.assert_array_equal(f[b+"_oof"],u)
            r=choice[b]["selected"]
            assert r==min(choice[b]["candidates"][1:],key=lambda c:c["training_cv_loss"])
            prefix=("" if b=="current" else "plain_")
            for name,family,key in [("constant","constant","_global"),("prompt",r["features"],"_w")]:
                w=f[b+key]
                a=rate(w,design(z,family))
                # An independent replay via tanh.
                np.testing.assert_allclose(a,1+np.tanh((np.c_[np.ones(len(x)),z[:,:len(w)-1]]@w)/2),
                                           atol=1e-12,rtol=0)
                assert (a>0).all() and (a<2).all()
                mult[prefix+name]=a
                logits[prefix+name]=logits[b]*a
                np.testing.assert_array_equal(logits[b]>0,logits[prefix+name]>0)
    ids=data[0][ix]
    with np.load(SRC/"evaluation"/"loss_predictions.npz") as f:
        np.testing.assert_array_equal(ids.astype("S64"),f["dev_id"])
        np.testing.assert_array_equal(current,f["raw_29951"])
    unique,first,inverse=np.unique(ids,return_index=True,return_inverse=True)
    assert len(unique)==3610
    for a in mult.values():np.testing.assert_allclose(a,a[first][inverse],atol=1e-10,rtol=0)
    return ids,data[3][ix],logits,mult,choice

def compute(data):
    ids,y,logits,mult,choice=predictions(data)
    labels,first,g=np.unique(ids,return_index=True,return_inverse=True)
    count=np.bincount(g)
    risk={k:np.logaddexp(0.,(1-2*y)*v) for k,v in logits.items()}
    for k,v in logits.items():
        np.testing.assert_allclose(risk[k],e.fit.nll(y,v),atol=1e-13,rtol=0)
    assert len(ids)==3808 and len(labels)==3610 and PLAN["bootstrap_draws"]==e.fit.BOOT==3000
    assert PLAN["bootstrap_seed"]==e.BOOT_SEED==5741
    diff=np.column_stack([risk[a]-risk[b] for a,b in PAIRS])
    ci=e.fit.paired_intervals(ids,diff).T
    np.testing.assert_allclose(ci,e.intervals(g,count,diff.T),rtol=0,atol=1e-12)
    def equal(v):return float(np.mean(np.bincount(g,weights=v)/count))
    comparison={}
    for j,(a,b) in enumerate(PAIRS):
        delta=diff[:,j]
        pp=expit(logits[a])-expit(logits[b])
        comparison[a+" minus "+b]=dict(delta=float(delta.mean()),ci=ci[j].tolist(),
            prompt_equal_delta=equal(delta),avg_abs_probability_change=float(abs(pp).mean()),
            pair_winner_changes=int(((logits[a]>0)!=(logits[b]>0)).sum()))
    metrics={k:dict(log_loss=float(v.mean()),prompt_equal_loss=equal(v),
                    accuracy=float(((logits[k]>0)==y).mean()),brier=float(((expit(logits[k])-y)**2).mean()))
                    for k,v in risk.items()}
    scales={k:dict(mean=float(v[first].mean()),sd=float(v[first].std()),
                   quantiles=np.quantile(v[first],[.05,.25,.5,.75,.95]).tolist())
                   for k,v in mult.items()}
    report=dict(train_votes=31456,train_prompts=29951,dev_prompts=len(labels),dev_votes=len(y),
                models={b:r["selected"] for b,r in choice.items()},metrics=metrics,
                comparison=comparison,scales=scales,plan=PLAN)
    e.save_npz(OUT/"dev.npz",dev_ids=ids.astype("S64"),**logits,**{"scale_"+k:v for k,v in mult.items()})
    with np.load(OUT/"dev.npz") as f:
        for k,v in logits.items():np.testing.assert_array_equal(v,f[k])
    with (OUT/"comparisons.csv").open("w",encoding="utf-8-sig",newline="") as s:
        w=csv.writer(s)
        w.writerow(["method","reference","loss","reference_loss","delta","ci_low","ci_high","relative_reduction_pct",
                    "prompt_equal_delta","winner_changes","avg_abs_probability_change"])
        for a,b in PAIRS:
            item=comparison[a+" minus "+b]
            u,v=metrics[a]["log_loss"],metrics[b]["log_loss"]
            w.writerow([a,b,u,v,item["delta"],*item["ci"],100*(v-u)/v,item["prompt_equal_delta"],
                        item["pair_winner_changes"],item["avg_abs_probability_change"]])
    with (OUT/"scales.csv").open("w",encoding="utf-8-sig",newline="") as s:
        w=csv.writer(s)
        w.writerow(["dev_prompt_digest","count","a_current","a_plain"])
        w.writerows(zip(labels,count,mult["prompt"][first],mult["plain_prompt"][first]))
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:v["log_loss"] for k,v in metrics.items()})
    print(comparison[PLAN["primary"]],comparison[PLAN["control"]])
    print(scales["prompt"])
if __name__=="__main__":
    with threadpool_limits(1):compute(source()[0])
