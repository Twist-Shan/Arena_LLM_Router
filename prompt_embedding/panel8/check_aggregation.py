"""Audit four trained variants, the transformations and the unclipped control."""
import csv, json
import numpy as np
from threadpoolctl import threadpool_limits
from judge_aggregation import SRC, OUT, METHODS, targets, factor, unit, standardize, percentiles
from evaluate import arguments, dump

def test_aggregation():
    # The loadings, intercepts and factor are exactly identifiable in a noiseless example.
    z=unit(np.arange(13.))
    a=np.array([2.,2.8,1.4,1.9])
    b=np.array([.7,.5,.25,.9])
    y=a[:,None]+b[:,None]*z
    for j in range(len(a)):y[j,j:j+2]=np.nan
    actual,intercept,slope,_=factor(y)
    for left,right in [(actual,z),(intercept,a),(slope,b)]:
        np.testing.assert_allclose(left,right,rtol=0,atol=1.e-9)
    t=np.array([[[.1],[.1],[.4],[np.nan],[.2]]])
    np.testing.assert_allclose(percentiles(t).ravel(),[1/6,1/6,1.,np.nan,2/3],equal_nan=True)
    np.testing.assert_allclose(standardize(t),standardize(3*t+.9),equal_nan=True,atol=1.e-10)

def check():
    test_aggregation()
    ids,axes,native,scaled,_=targets()
    with (SRC/"embedding.csv").open(encoding="utf-8-sig") as f:
        old={d["id"]:[float(d[k]) for k in axes] for d in csv.DictReader(f)}
    np.testing.assert_allclose(4*native["raw"],[old[p] for p in ids],rtol=0,atol=1.e-10)
    with (OUT/"embeddings.csv").open(encoding="utf-8-sig") as f:
        file={(d["id"],d["method"]):[float(d[k]) for k in axes] for d in csv.DictReader(f)}
    assert len(file)==800
    for k in METHODS:
        np.testing.assert_allclose(scaled[k],[file[p,k] for p in ids],atol=1.e-12)
    data,_,rows,_=arguments()
    tr=data[7]>=0
    labels={r["id"]:r["key"] for r in rows[:5000] if r["part"]=="train"}
    position={labels[pid]:i for i,pid in enumerate(ids)}
    audit={}
    with np.load(OUT/"weights.npz",allow_pickle=False) as w:
        order={pid:j for j,pid in enumerate(w["anchor_id"].astype(str))}
        ix=[position[pid] for pid in order]
        anchors=w["anchor"]
        # Independent augmented-system implementation. Never clips the native control.
        dot=anchors@anchors.T
        A=np.ones((201,201))
        A[:-1,:-1]=(dot+dot**2)/2+np.eye(200)
        A[-1,-1]=0.
        inverse=np.linalg.inv(A)
        K=np.ones((len(tr),201))
        dot=data[5]@anchors.T
        K[:,:-1]=(dot+dot**2)/2
        at=[i for i,pid in enumerate(data[0]) if pid in order]
        assert tr[at].all()
        which=[order[data[0][i]] for i in at]
        def direct(embed):
            anchor_targets=embed[ix]
            params=inverse[:,:-1]@anchor_targets
            result=K@params
            loo=anchor_targets-params[:-1]/np.diag(inverse)[:-1,None]
            result[at]=loo[which]
            return params,result
        for k in METHODS:
            phis=[]
            for name in (k,"free_"+k):
                params,unbounded=direct(scaled[name])
                np.testing.assert_allclose(params,w[name+"_alpha"],rtol=0,atol=1.e-11)
                n=(unbounded<0)|(unbounded>1)
                audit[name]={"train_clipped":int(n[tr].sum()),"dev_clipped":int(n[~tr].sum()),
                             "range":[float(unbounded.min()),float(unbounded.max())]}
                if name.startswith("free_"):assert not n.any()
                transformed=unbounded.clip(0,1)
                np.testing.assert_allclose(transformed[tr].mean(0),w[name+"_mu"],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(transformed[tr].std(0),w[name+"_scale"],atol=1.e-10,rtol=0)
                phis.append((transformed-w[name+"_mu"])/w[name+"_scale"])
            _,unbounded=direct(native[k])
            plain=(unbounded-unbounded[tr].mean(0))/unbounded[tr].std(0)
            deviation=float(np.max(abs(plain-phis[1])))
            assert deviation<1.e-8
            audit["free_"+k]["max_abs_error_vs_direct"]=deviation
            if k=="raw":reference=phis[0]
            audit[k]["avg_dev_corr_with_raw"]=float(np.mean((phis[0][~tr]-phis[0][~tr].mean(0))/phis[0][~tr].std(0)*
                                                       (reference[~tr]-reference[~tr].mean(0))/reference[~tr].std(0)))
    dump(OUT/"checks.json",audit)
    for k,v in audit.items():print(k,v)
if __name__=="__main__":
    with threadpool_limits(limits=1):check()
