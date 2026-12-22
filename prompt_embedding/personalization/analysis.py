"""Prompt information, human comparisons, and policy projections for a frozen 52-way router."""
from collections import Counter
import json
import numpy as np
from scipy.special import expit
from context import OUT, P, e, inputs, FIT, intervals, observed, save, table, threadpool_limits

def human(d):
    ids,a,b,y,u,s=(d[k] for k in ("ids","a","b","y","logits","bt"))
    main=u["combined"]
    gb=u["global"]
    full=(a==d["best"])|(b==d["best"])
    rank=np.argsort(np.argsort(-s))+1
    subsets={"all":np.ones(len(ids),bool),"global_on_ballot":full,"other":~full,
             "both_top_10":(rank[a]<=10)&(rank[b]<=10)}
    out={k:observed(ids[m],y[m],gb[m],main[m]) for k,m in subsets.items() if m.sum()}
    out["vs_shared"]=observed(ids,y,u["shared"],main)
    out["shared_vs_global"]=observed(ids,y,gb,u["shared"])
    out["vs_need"]=observed(ids,y,u["raw"],main)
    out["scalar_vs_global"]=observed(ids,y,gb,u["scalar"])
    out["fixed_vs_global"]=observed(ids,y,gb,u["fixed"])
    out["losses"]={k:float(FIT.nll(y,v).mean()) for k,v in u.items()}
    g=d["group"];count=d["count"]
    def eq(v):return np.bincount(g,weights=v)/count
    out["equal_prompt"]=dict(global_loss=float(eq(FIT.nll(y,gb)).mean()),router_loss=float(eq(FIT.nll(y,main)).mean()),
        accuracy_delta=float(eq(((main>0)==y).astype(float)-((gb>0)==y)).mean()))
    table("observed.csv",["subset",*list(out["all"])],([k,*list(row.values())] for k,row in out.items() if "flips" in row))
    return out

def all_swaps(d):
    # Exact expectation under a wrong, uniform donor prompt, with no self-match.
    # For repeated donors average over their rows before giving each prompt weight one.
    ids,a,b,y,U,g,count=(d[k] for k in ("ids","a","b","y","U","group","count"))
    weight=1/count[g]
    assert abs(weight.sum()-len(count))<1e-8
    res=[]
    for start in range(0,len(ids),128):
        sel=slice(start,start+128)
        u=U[:,a[sel]].T-U[:,b[sel]].T
        w=weight[None,:]*(g[sel,None]!=g[None,:])/(len(count)-1)
        np.testing.assert_allclose(w.sum(1),1,atol=1e-12,rtol=0)
        loss=(w*np.logaddexp(0.,(1.-2*y[sel,None])*u)).sum(1)
        acc=(w*((u>0)==y[sel,None])).sum(1)
        # This is the loss of the expected probability, not the expectation of the loss.
        blind=(w*expit(u)).sum(1)
        blind_nll=-np.log(np.where(y[sel]==1,blind,1.-blind))
        res.append(np.column_stack([loss,acc,blind_nll,(blind>.5)==y[sel]]))
    sl,sa,bl,ba=np.vstack(res).mean(0)
    return dict(loss=float(sl),accuracy=float(sa),mean_probability_loss=float(bl),mean_probability_accuracy=float(ba))

def within_pair(d):
    # Use one row per prompt. Fix orientation and the pair, then permute the prompt only.
    i=d["first"];a=d["a"][i];b=d["b"][i];y=d["y"][i]
    y=np.where(a<b,y,1-y)
    u=np.where(a<b,1.,-1.)*d["logits"]["combined"][i]
    pairs=np.minimum(a,b)*52+np.maximum(a,b)
    _,ix,cnt=np.unique(pairs,return_inverse=True,return_counts=True)
    same=cnt[ix]>1
    def mean_group(v):return np.bincount(ix,weights=v)[ix]/cnt[ix]
    # Expectation over uniform permutations within a pair (fixed points allowed).
    correct=(u>0)==y
    base=np.logaddexp(0.,u)
    randloss=mean_group(base)-y*mean_group(u)
    randacc=np.where(y==1,mean_group(u>0),1-mean_group(u>0))
    # Auxiliary randomization diagnostic: the same shuffled inputs and candidate pairs.
    rng=np.random.default_rng(6173)
    trials=3000
    score=np.zeros(trials)
    order=np.argsort(ix,kind="stable")
    blocks=np.split(order,np.cumsum(cnt)[:-1])
    for block in blocks:
        if len(block)<=1:continue
        col=rng.random((trials,len(block))).argsort(1)
        score+=np.sum(u[block][col]*y[block],axis=1)
    perm=(base[same].sum()-score)/same.sum()
    actual=FIT.nll(y,u)[same].mean()
    assert abs(perm.mean()-randloss[same].mean())<.001
    return dict(pairs=int((cnt>1).sum()),prompts=int(same.sum()),loss=float(actual),
       shuffled_loss=float(randloss[same].mean()),accuracy=float(correct[same].mean()),
       shuffled_accuracy=float(randacc[same].mean()),permutation_seed=6173,draws=trials,
       perm_low_high=np.quantile(perm,[.025,.975]).tolist(),
       randomization_tail=float((1+(perm<=actual).sum())/(1+trials)))

def policies(d):
    names,bt,g,count,m,U=(d[k] for k in ("names","bt","group","count","best","U"))
    avg=d["avg"]
    top=d["top"]["combined"]
    q=np.arange(len(top))
    assert np.array_equal(top,avg.argmax(1))
    def eq(v):return np.bincount(g,weights=v)/count
    def stats(choice):
        changed=choice!=m
        vv=avg[q,choice]-avg[:,m]
        direct=eq(expit(U[np.arange(len(g)),choice[g]]-U[:,m]))
        return dict(changed=int(changed.sum()),selected=int(len(set(choice))),average_win=float(avg[q,choice].mean()),
              diff_vs_global=float(vv.mean()),direct_vs_global=float(direct.mean()),
              direct_changed=float(direct[changed].mean()) if changed.any() else None)
    changed=top!=m
    ptop=d["train_pairs"][m,top]
    family=np.array([v.startswith("gemini-2.5-pro") for v in names])
    assert family[m] and family.sum()==3
    # Sensitivity: keep the 51-opponent reference fixed; only restrict who can be selected.
    keep=np.flatnonzero(~family|(np.arange(52)==m))
    strict=keep[avg[:,keep].argmax(1)]
    seen=np.flatnonzero((d["train_pairs"][m]>0)|(np.arange(52)==m))
    allowed=seen[avg[:,seen].argmax(1)]
    r=dict(global_model=str(names[m]),prompts=len(q),global_selection=int((top==m).sum()),
        same_line=int(family[top].sum()),preview_switches=int(family[top[changed]].sum()),
        no_training_comparison=int((changed&(ptop==0)).sum()),baseline=stats(np.full(len(top),m)),router=stats(top),
        drop_two_previews=stats(strict),require_training_pair=stats(allowed),
        raw_choice=stats(d["top"]["raw"]),fixed_choice=stats(d["top"]["fixed"]))
    # For the random reassignment control, hold the exact model counts fixed.
    expected=avg.mean(0)[top].mean()
    r.update(assigned_randomly=float(expected),matching_increment=float(avg.max(1).mean()-expected),
           most_popular=str(names[np.argmax(np.bincount(top,minlength=52))]),
           best_average=str(names[avg.mean(0).argmax()]))
    # The true logged candidate pair is observable on only a subset of prompts.
    a,b,y=(d[k] for k in ("a","b","y"))
    overlap=changed[g]&(((a==m)&(b==top[g]))|((b==m)&(a==top[g])))
    winner=np.where(y==1,a,b)
    hits=np.bincount(g[overlap],minlength=len(q))
    wins=np.bincount(g[overlap&(winner==top[g])],minlength=len(q))
    r["direct_votes"]=int(hits.sum())
    r["direct_prompts"]=int((hits>0).sum())
    r["direct_router_wins"]=int(wins.sum())
    r["direct_fixed_wins"]=int(hits.sum()-wins.sum())
    r["observed_by_name"]=dict(Counter(str(v) for v in names[top[g[overlap]]]))
    direct=eq(expit(U[np.arange(len(g)),top[g]]-U[:,m]))
    gain=avg[q,top]-avg[:,m]
    r["direct_contribution_pp_if_half_on_equal"]=float((direct.mean()-.5)*100)
    r["off_support_gain"]=float(gain[changed&(ptop==0)].sum()/len(q))
    r["family_gain"]=float(gain[changed&family[top]].sum()/len(q))
    # Do not impute the unobserved human choices.
    table("policy.csv",["prompt_digest","picks","global_top","switched","seen_train_pair_count","direct_dev_votes","direct_router_wins",
       "predicted_router_avg","predicted_global_avg","predicted_gain","predicted_direct_win"],
       ([d["unique"][i],names[top[i]],names[m],int(changed[i]),ptop[i] if changed[i] else "",hits[i],wins[i],
         avg[i,top[i]],avg[i,m],gain[i],direct[i]] for i in q))
    freq=np.bincount(top,minlength=52)
    table("models.csv",["model","BT_rank","BT_strength","BT_average_win","picks","fraction","train_duels_with_top","direct_dev_votes",
                         "router_wins","projected_increment_pp"],
          ([names[j],z+1,bt[j],d["bt_wr"][j],freq[j],freq[j]/len(q),d["train_pairs"][m,j] if j!=m else "",
             int(hits[top==j].sum()),int(wins[top==j].sum()),gain[top==j].sum()*100/len(q)] for z,j in enumerate(np.argsort(-bt))))
    return r

def run():
    data=inputs()
    r=dict(heldout=human(data),wrong_prompt=all_swaps(data),same_pair_shuffle=within_pair(data),policy=policies(data))
    save("report.json",r)
    print(r["wrong_prompt"],r["same_pair_shuffle"],r["policy"]["router"],flush=True)
if __name__=="__main__":
    with threadpool_limits(1):run()
