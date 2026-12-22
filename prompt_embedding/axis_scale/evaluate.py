"""Evaluate fixed axis models, compare matched votes and compute routing changes."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from routing import scores,route,csvfile
from train import f,OUT,plan

PAIRS=[("combined","scalar"),("combined","fixed"),("axis","raw"),("combined","raw"),("fixed","scalar"),
       ("axis","scalar"),("combined","axis"),("scalar","raw")]

def evaluate():
    data=f.source()[0]
    ids,a,b,y,n,logits,utilities,gates,scalar,coef=scores(data)
    stats,scales=route(ids,a,b,y,n,utilities,gates,scalar,coef)
    unique,ix,group,count=np.unique(ids,return_index=True,return_inverse=True,return_counts=True)
    assert len(ids)==3808 and len(unique)==3610
    loss={k:np.logaddexp(0.,(1-2*y)*v) for k,v in logits.items()}
    for name in logits:
        np.testing.assert_allclose(loss[name],f.e.fit.nll(y,logits[name]),rtol=0,atol=1e-12)
    def byprompt(v):return np.bincount(group,weights=v)/count
    metrics={k:dict(nll=float(v.mean()),prompt_equal=float(byprompt(v).mean()),
             accuracy=float(((logits[k]>0)==y).mean()),brier=float(np.mean((expit(logits[k])-y)**2)))
             for k,v in loss.items()}
    old=f.e.read(f.OUT/"report.json")
    for k,h in (("raw","current"),("scalar","prompt")):
        assert abs(metrics[k]["nll"]-old["metrics"][h]["log_loss"])<1e-12
    delta=np.column_stack([loss[x]-loss[r] for x,r in PAIRS])
    ci=f.e.fit.paired_intervals(ids,delta).T
    assert plan["draws"]==f.e.fit.BOOT and plan["seed"]==f.e.BOOT_SEED
    np.testing.assert_allclose(ci,f.e.intervals(group,count,delta.T),atol=1e-12,rtol=0)
    comparisons={}
    for i,(x,r) in enumerate(PAIRS):
        flip=(logits[x]>0)!=(logits[r]>0)
        correct=(logits[x]>0)==y
        dif=delta[:,i]
        comparisons[x+" minus "+r]=dict(delta=float(dif.mean()),ci=ci[i].tolist(),
            relative_pct=float(100*dif.mean()/loss[r].mean()),prompt_equal_delta=float(byprompt(dif).mean()),
            pair_flips=int(flip.sum()),corrected=int((flip&correct).sum()),new_errors=int((flip&~correct).sum()),
            avg_abs_probability_change=float(np.abs(expit(logits[x])-expit(logits[r])).mean()),
            nll_contribution_flipped=float(dif[flip].sum()/len(y)),
            nll_contribution_unchanged=float(dif[~flip].sum()/len(y)))
    report=dict(plan=plan,selected=f.e.read(OUT/"selection.json")["chosen"],train_votes=31456,
        train_prompts=29951,dev_votes=len(ids),dev_prompts=len(unique),metrics=metrics,
        comparisons=comparisons,routing=stats,scales=scales)
    f.e.save_npz(OUT/"dev.npz",ids=ids.astype("S64"),**logits,**{"gate_"+k:v for k,v in gates.items()})
    csvfile("results.csv",["model","reference","log_loss","delta","low95","high95","accuracy",
            "pair_flips","corrected","new_errors","prompt_equal_delta"],
            ([x,r,metrics[x]["nll"],v["delta"],*v["ci"],metrics[x]["accuracy"],v["pair_flips"],
              v["corrected"],v["new_errors"],v["prompt_equal_delta"]]
             for x,r in PAIRS for v in [comparisons[x+" minus "+r]]))
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({k:v["nll"] for k,v in metrics.items()})
    print(comparisons[plan["primary"]])
    print({k:v for k,v in stats[plan["primary"]].items() if k!="switched_ordered_pairs"})
if __name__=="__main__":
    with threadpool_limits(1):evaluate()
