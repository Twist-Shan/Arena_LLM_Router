"""Additional paired contrasts for the last 500 scores and per-judge training blocks."""
import numpy as np
from threadpoolctl import threadpool_limits
from labels import aligned,OUT,REPS,dump,fit,read

def main():
    data,idx,_,_=aligned()
    ids,a,b,y,_,_,_,folds,_,_=data
    res={}
    for which,mask in (("direct",idx>=1000),("proxy",folds<0)):
        with np.load(OUT/f"{which}_predictions.npz") as p:
            metrics={}
            for name in p.files:
                if name.endswith("_1000"):
                    pre=name[:-5]
                    v=p[name]
                    for c in ("100","500"):
                        u=p[pre+"_"+c]
                        metrics[name+" minus "+pre+"_"+c]=fit.compare_two(ids[mask],y[mask],u,v)
            res[which]=metrics
    d=read(OUT/"direct.json")
    for k in REPS:
        key=k+"_1000 minus "+k+"_100"
        np.testing.assert_allclose(res["direct"][key]["ci"],d["deltas"][key]["ci"],atol=1e-12)
    print(res["proxy"]["shared_N_D_1000 minus shared_N_D_500"])
    dump(OUT/"marginal.json",res)

if __name__=="__main__":
    with threadpool_limits(limits=1):main()
