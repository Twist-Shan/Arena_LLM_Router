"""Compute top-one policy over all 52 options and audit observed human coverage."""
from collections import Counter
import csv
from scipy.special import expit
import numpy as np
from train import OUT,ROOT,f,codes,base,parts,plan,predict

def csvfile(name,fields,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as out:
        w=csv.writer(out)
        w.writerow(fields)
        w.writerows(rows)

def scores(data):
    selection=f.e.read(OUT/"selection.json")
    assert selection["plan"]==plan and selection["training_script"]==f.e.sha(OUT.parents[1]/"axis_scale"/"train.py")
    assert selection["model_sha"]==f.e.sha(OUT/"model.npz")
    assert selection["bases"]==[f.e.sha(base.file(k)) for k in range(5)]
    assert all(row==min(selection["grid"][m],key=lambda r:r["loss"]) for m,row in selection["chosen"].items())
    ids,a,b,y,tags,x,shape,folds=data[:8]
    ix,n,u,h,coef=parts(data,-1)
    idx=np.arange(len(ix))
    with np.load(base.file(-1)) as p:
        std=[(z[ix]-p[s+"_mean"])/p[s+"_scale"] for z,s in
             [(tags,"tags"),(x,"text"),(shape,"shape")]]
        z=np.column_stack([np.ones(len(ix)),*std])
        v=np.clip(np.c_[std[0],std[2]],-3.,3.)
        i,j=np.triu_indices(v.shape[1])
        phi=np.c_[(v-p["linear_mean"])/p["linear_scale"],
                  (v[:,i]*v[:,j]-p["poly_mean"])/p["poly_scale"],std[1]]
        # Reconstruct model utilities by separating the recentered intercept.
        other=z@p["current_coef"][:,:-10].T+np.outer(phi@p["gate"],p["strength"])
        residual=other-p["need_mean"]@coef.T
        baseline=residual+n@coef.T
    np.testing.assert_allclose(baseline[idx,a[ix]]-baseline[idx,b[ix]],u,rtol=0,atol=1e-9)
    gates={}
    with np.load(OUT/"model.npz") as fit,np.load(f.OUT/"dev.npz") as old:
        assert list(fit["axes"])==codes
        np.testing.assert_array_equal(old["dev_ids"],ids[ix].astype("S64"))
        inp=np.c_[np.ones(len(ix)),(n-fit["mu"])/fit["sd"]]
        scalar=2*expit(inp@fit["scalar"])
        np.testing.assert_allclose(scalar,old["scale_prompt"],atol=1e-11,rtol=0)
        logits={"raw":u,"scalar":old["prompt"]}
        utilities={"raw":baseline,"scalar":baseline*scalar[:,None]}
        for m in plan["methods"]:
            s=np.ones(len(ix)) if m=="axis" else scalar
            logits[m],gates[m]=predict(fit[m],inp,u,h,s)
            assert ((gates[m]>0)&(gates[m]<2)).all()
            utilities[m]=s[:,None]*(residual+(n*gates[m])@coef.T)
        csvfile("weights.csv",["model","input",*codes],
          ([m,lab,*row] for m in plan["methods"] for lab,row in zip(["intercept",*codes],fit[m])))
    for m,U in utilities.items():
        np.testing.assert_allclose(U[idx,a[ix]]-U[idx,b[ix]],logits[m],atol=1e-9,rtol=0)
    return ids[ix],a[ix],b[ix],y[ix],n,logits,utilities,gates,scalar,coef

def meanwin(u):
    rates=[]
    for batch in np.array_split(u,32):
        v=expit(batch[:,:,None]-batch[:,None,:])
        rates.append((v.sum(2)-.5)/(u.shape[1]-1))
    wr=np.vstack(rates)
    np.testing.assert_allclose(wr.mean(1),.5,atol=1e-13,rtol=0)
    np.testing.assert_array_equal(np.argmax(wr,axis=1),np.argmax(u,axis=1))
    return wr

def summary(v):
    if len(v)==0:return None
    return dict(mean=float(v.mean()),median=float(np.median(v)),q10=float(np.quantile(v,.1)),
                q90=float(np.quantile(v,.9)))

def route(ids,a,b,y,n,utilities,gates,scalar,coef):
    names=f.e.read(ROOT/"local"/"logloss_pilot"/"model_index.json")["models"]
    assert len(names)==52 and names==sorted(set(names))
    prompts,first,g,cnt=np.unique(ids,return_index=True,return_inverse=True,return_counts=True)
    for gate in [*gates.values(),n,scalar]:
        np.testing.assert_allclose(gate,gate[first][g],atol=1e-10,rtol=0)
    win={k:meanwin(U) for k,U in utilities.items()}
    avg={}
    for k,z in win.items():
        v=np.zeros((len(prompts),len(names)))
        np.add.at(v,g,z)
        avg[k]=v/cnt[:,None]
    top={k:z.argmax(1) for k,z in avg.items()}
    rank={k:np.argsort(-z,axis=1) for k,z in avg.items()}
    assert (win["raw"].argmax(1)==win["scalar"].argmax(1)).all()
    stats={}
    order=np.arange(len(prompts))
    winner=np.where(y==1,a,b)
    def change(before,after):
        old=top[before]
        new=top[after]
        switched=old!=new
        j=order[switched]
        tally=Counter(zip(old[j],new[j]))
        direct=switched[g]&(((a==old[g])&(b==new[g]))|((b==old[g])&(a==new[g])))
        prev_margin=avg[before][order,old]-avg[before][order,rank[before][:,1]]
        new_margin=avg[after][order,new]-avg[after][order,rank[after][:,1]]
        prev_place=(rank[before][j]==new[j,None]).argmax(1)+1
        rank_diff=(rank[before]!=rank[after])
        ch=win[before].argmax(1)!=win[after].argmax(1)
        return dict(top1_changed=int(len(j)),fraction=float(switched.mean()),row_top1_changed=int(ch.sum()),
              changed_ranking=int(rank_diff.any(1).sum()),top3_set_changed=int(np.any(
                  np.sort(rank[before][:,:3],axis=1)!=np.sort(rank[after][:,:3],axis=1),axis=1).sum()),
              from_runner_up=int((prev_place==2).sum()),from_top3=int((prev_place<=3).sum()),
              before_margin_changed=summary(prev_margin[j]),before_margin_kept=summary(prev_margin[~switched]),
              after_margin_changed=summary(new_margin[j]),old_rank_of_new=summary(prev_place),
              switched_ordered_pairs=[dict(before=names[l],after=names[r],count=t) for (l,r),t in tally.most_common()],
              head_to_head_prompts=len(set(ids[direct])),head_to_head_votes=int(direct.sum()),
              new_wins=int((winner[direct]==new[g][direct]).sum()),old_wins=int((winner[direct]==old[g][direct]).sum()))
    for k in ["combined","axis","fixed","raw"]:
        stats[k+" minus scalar"]=change("scalar",k)
    stats["axis minus raw"]=change("raw","axis")
    stats["combined minus fixed"]=change("fixed","combined")
    stats["combined minus raw"]=change("raw","combined")
    before=top["scalar"]
    after=top["combined"]
    indices=np.flatnonzero(before!=after)
    old_gap=avg["scalar"][order,before]-avg["scalar"][order,rank["scalar"][:,1]]
    new_gap=avg["combined"][order,after]-avg["combined"][order,rank["combined"][:,1]]
    prev_place=(rank["scalar"]==after[:,None]).argmax(1)+1
    # Exact per-coordinate additions to the new-vs-old utility difference.
    contrib=(scalar[first,None]*n[first]*(gates["combined"][first]-1.)*(coef[after]-coef[before]))
    shift=utilities["combined"]-utilities["scalar"]
    np.testing.assert_allclose(contrib.sum(1),shift[first,after]-shift[first,before],atol=1e-9,rtol=0)
    dominant=np.argmax(abs(contrib),1)
    info=stats["combined minus scalar"]
    info["largest_abs_contribution"]=dict(Counter(codes[i] for i in dominant[indices]))
    info["original_lead_under_one_pp"]=int((old_gap[indices]<.01).sum())
    info["matched_input_disagreements"]=int(sum(len(set(win["scalar"][g==i].argmax(1)))>1 for i in order[cnt>1]))
    direct=(before[g]!=after[g])&(((a==before[g])&(b==after[g]))|((b==before[g])&(a==after[g])))
    hits=np.bincount(g[direct],minlength=len(prompts))
    wins=np.bincount(g[direct&(winner==after[g])],minlength=len(prompts))
    csvfile("switches.csv",["prompt_digest","votes","previous","new","previous_rank_of_new","old_gap","new_gap",
            "direct_votes","new_wins","largest_abs_axis",*["delta_"+k for k in codes]],
            ([prompts[i],cnt[i],names[before[i]],names[after[i]],prev_place[i],old_gap[i],new_gap[i],hits[i],
              wins[i],codes[dominant[i]],*contrib[i]] for i in indices))
    csvfile("routes.csv",["prompt_digest","votes",*top,"scalar_gap","combined_gap","scalar_multiplier",*codes],
            ([prompts[i],cnt[i],*[names[t[i]] for t in top.values()],old_gap[i],new_gap[i],scalar[first[i]],
              *gates["combined"][first[i]]] for i in order))
    counts={k:np.bincount(z,minlength=52) for k,z in top.items()}
    csvfile("share.csv",["model",*top,"net_combined_vs_scalar"],
            ([name,*[z[i] for z in counts.values()],counts["combined"][i]-counts["scalar"][i]]
             for i,name in enumerate(names)))
    f.e.save_npz(OUT/"mean_win.npz",prompts=prompts.astype("S64"),models=names,**avg)
    return stats,{k:summary(gates["combined"][first,j]) for j,k in enumerate(codes)}
