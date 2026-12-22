"""Reconstruct held-out proxy predictions from saved coefficients independent of optimizer."""
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from compare import fit, OUT, NAMES, read, inputs

def check():
    ids,keys,n,m,d,reps,hashes=inputs()
    assert hashes==read(OUT/"labels.json")["hashes"]
    with np.load(OUT/"embeddings.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        for name,x in reps.items():np.testing.assert_array_equal(f[name],x)
    data=fit.load_data()
    pid,a,b,y,tags,x,shape,folds,orig,_=data
    dev=folds<0
    assert not set(pid[dev])&set(keys.values())
    # Check that the fixed prior excluded this entire batch.
    with np.load(OUT/"direct_oof.npz") as f:
        local=np.isin(pid,list(keys.values()))
        assert local.sum()==105
        inv={v:k for k,v in keys.items()}
        np.testing.assert_array_equal(f["prompt_ids"],[inv[k] for k in pid[local]])
        for name,z in (("a",a),("b",b),("y",y)):
            np.testing.assert_array_equal(f[name],z[local])
        train=(folds>=0)&~local
        s=f["external_s"]
        residual=expit(s[a[train]]-s[b[train]])-y[train]
        gradient=s+np.bincount(a[train],weights=residual,minlength=len(s))-np.bincount(b[train],weights=residual,minlength=len(s))
        assert np.max(abs(gradient))<0.002
    scores=read(OUT/"proxy.json")
    with np.load(OUT/"proxy_dev.npz") as f,np.load(OUT/"proxy_weights.npz") as w:
        np.testing.assert_array_equal(f["keys"],pid[dev].astype("S64"))
        assert set(w["anchor_id"].astype(str))==set(orig)
        s=x[dev]@w["anchor"].T
        z=np.clip((s+s**2)/2@w["alpha"][:-1]+w["alpha"][-1],0,1)
        common=[(values[dev]-w[key+"_mean"])/w[key+"_scale"] for key,values in zip(("tags","text","shape"),(tags,x,shape))]
        for name,block in zip(NAMES,np.split(z,[10,20],axis=1)):
            t=(block-w[name+"_mean"])/w[name+"_scale"]
            t[:,~w[name+"_keep"]]=0
            for key,group in (("solo","solo"),("aug","augmented")):
                design=np.column_stack([np.ones(len(t)),*(common if key=="aug" else []),t])
                strengths=design@w[key+"_"+name].T
                idx=np.arange(len(t))
                u=strengths[idx,a[dev]]-strengths[idx,b[dev]]
                np.testing.assert_allclose(u,f[key+"_"+name],atol=1.e-9,rtol=0)
                risk=-np.log(expit((2*y[dev]-1)*u)).mean()
                np.testing.assert_allclose(risk,scores[group]["loss"][name],rtol=0,atol=1.e-12)
    print("Verified six proxy fits, ten-axis score masks, and 100-prompt prior exclusion.")
if __name__=="__main__":
    with threadpool_limits(limits=1):check()
