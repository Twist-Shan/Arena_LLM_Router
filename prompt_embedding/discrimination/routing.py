"""Verify full 52-way mean-win routing for each observed development input."""
from features import OUT,source,PLAN,e
from threadpoolctl import threadpool_limits
from base import file
import numpy as np
from scipy.special import expit
import json,csv

def main():
    data=source()[0]
    ids,a,b,_,tags,x,shape,folds=data[:8]
    dev=folds<0
    with np.load(file(-1)) as p,np.load(OUT/"dev.npz") as f:
        np.testing.assert_array_equal(f["dev_ids"],ids[dev].astype("S64"))
        base=[(z[dev]-p[n+"_mean"])/p[n+"_scale"] for z,n in
              [(tags,"tags"),(x,"text"),(shape,"shape")]]
        features=np.column_stack([np.ones(dev.sum()),*base,(p["need"]-p["need_mean"])/p["need_scale"]])
        core=np.clip(np.c_[base[0],base[2]],-3,3)
        i,j=np.triu_indices(core.shape[1])
        phi=np.c_[(core-p["linear_mean"])/p["linear_scale"],
                  (core[:,i]*core[:,j]-p["poly_mean"])/p["poly_scale"],base[1]]
        scores=features@p["current_coef"].T+np.outer(phi@p["gate"],p["strength"])
        n,m=scores.shape
        assert (n,m)==(3808,52)
        observed=scores[np.arange(n),a[dev]]-scores[np.arange(n),b[dev]]
        np.testing.assert_allclose(observed,f["current"],atol=1e-8,rtol=0)
        mult=f["scale_prompt"]
        np.testing.assert_allclose(mult*observed,f["prompt"],atol=1e-8,rtol=0)
    def average_win(z):
        rates=[]
        for batch in np.array_split(z,32):
            pairs=expit(batch[:,:,None]-batch[:,None,:])
            rates.append((pairs.sum(2)-.5)/(m-1))
        return np.vstack(rates)
    before,after=average_win(scores),average_win(scores*mult[:,None])
    change=int((before.argmax(1)!=after.argmax(1)).sum())
    changes=int(np.any(np.argsort(before,axis=1)!=np.argsort(after,axis=1),axis=1).sum())
    assert change==changes==0
    out=dict(votes=n,prompts=len(set(ids[dev])),models=m,top1_changes=change,ranking_changes=changes,
             top1_avg_abs_win_change=float(abs(before.max(1)-after.max(1)).mean()))
    (OUT/"routing.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    with np.load(OUT/"calibration.npz") as f:
        assert e.read(OUT/"choice.json")["training_choices"]["current"]["selected"]["features"]=="need"
        w=f["current_w"]
        with (OUT/"coefficients.csv").open("w",encoding="utf-8-sig",newline="") as c:
            writer=csv.writer(c)
            writer.writerow(["axis","mean","sd","coefficient"])
            writer.writerow(["intercept",0,1,w[0]])
            writer.writerows(zip(e.AXES,f["mean"][:10],f["sd"][:10],w[1:]))
    print(out)
if __name__=="__main__":
    with threadpool_limits(1):main()
