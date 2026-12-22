"""Reconstruct scores from shared effects. Separate probability changes from winner changes."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from nonlinear import load, OUT
import fit

def main():
    ids,a,b,y,tags,x,shape,folds,baseline=load()
    dev=folds<0
    results={}
    runs=["nonlinear"]
    if (OUT/"semantic_gap.json").exists() and json.loads((OUT/"semantic_gap.json").read_text())["dev_evaluated"]:
        runs.append("semantic_gap")
    for run in runs:
        doc=json.loads((OUT/(run+".json")).read_text())
        with np.load(OUT/(run+"_weights.npz")) as par:
            label=str(par["selected"])
            assert label==doc["selected_candidate"]
            np.testing.assert_array_equal(ids[dev].astype("S64"),par["dev_id"])
            std=[(z[dev]-par[k+"_mean"])/par[k+"_scale"] for k,z in zip(("tags","text","shape"),(tags,x,shape))]
            core=np.column_stack([np.ones(dev.sum()),*std])@par[label+"_main"].T
            z=np.clip(np.column_stack([std[0],std[2]]),-3,3)
            i,j=np.triu_indices(z.shape[1])
            phi=[(z-par["linear_mean"])/par["linear_scale"]]
            if label!="linear":
                phi.append((z[:,i]*z[:,j]-par["poly_mean"])/par["poly_scale"])
            if run=="semantic_gap":
                phi.append(std[1])
            f=np.column_stack(phi)@par[label+"_shared"]
            scores=core+np.outer(f,par["strength"])
            u=scores[np.arange(len(f)),a[dev]]-scores[np.arange(len(f)),b[dev]]
            np.testing.assert_allclose(u,par["logits"],rtol=0,atol=1.e-10)
            risk=fit.nll(y[dev],u)
            np.testing.assert_allclose(risk.mean(),doc["dev_candidate"],rtol=0,atol=1e-12)
            base=baseline[dev]
            diff=risk-fit.nll(y[dev],base)
            flip=(u>0)!=(base>0)
            train_diff=fit.nll(y[~dev],par["oof_logits"])-fit.nll(y[~dev],baseline[~dev])
            row=dict(dev_nll=float(risk.mean()),dev_delta_vs_structure=fit.compare_two(ids[dev],y[dev],base,u),
                     oof_delta_per_fold_vs_structure=[float(train_diff[folds[~dev]==k].mean()) for k in range(5)],
                     mean_probability_shift=float(abs(expit(u)-expit(base)).mean()),
                     dev_pairs_flipped=int(flip.sum()),n_votes=len(flip),
                     net_correct_change=int(((u>0)==y[dev]).sum()-((base>0)==y[dev]).sum()),
                     nll_delta_contribution_unchanged=float(diff[~flip].sum()/len(diff)),
                     nll_delta_contribution_flipped=float(diff[flip].sum()/len(diff)))
            np.testing.assert_allclose(diff.mean(),row["nll_delta_contribution_unchanged"]+row["nll_delta_contribution_flipped"],atol=1e-12)
            results[run]=row
    print(results)
    fit.dump_json(OUT/"gap_check.json",results)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
