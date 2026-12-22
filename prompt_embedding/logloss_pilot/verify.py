"""Recompute development predictions from saved weights and independently verify alignment."""
import json
import numpy as np
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

import fit
from probe import SEVEN, EXTRA


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def transform(checkpoint, x, tags, shape):
    s=x@checkpoint["anchor"].T
    alpha=checkpoint["alpha"]
    scores=np.clip((s+s*s)@alpha[:-1]/2+alpha[-1],0,1)
    normalized=[(v-checkpoint[k+"_mean"])/checkpoint[k+"_scale"]
                for k,v in zip(fit.FEATURES,(tags,x,shape,scores))]
    return normalized


def verify(data,out,mixture=True):
    ids,a,b,y,tags,x,shape,folds,teacher,names=data
    dev=folds==-1
    with (fit.LOCAL/"private/votes.jsonl").open(encoding="utf8") as stream:
        models=sorted({v[k] for v in map(json.loads,stream) if v["split"]=="train" for k in ("a","b")})
    assert len(models)==52 and len(set(ids[~dev]))==29951 and not set(ids[dev])&set(ids[~dev])
    assert not set(ids[dev])&set(teacher)
    result=read(out/"dev.json")
    conf=read(out/"train_choice.json")
    labels=list(fit.SETTINGS)
    assert list(conf["base_settings"])==labels
    with np.load(out/"predictions.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids.astype("S64"))
        np.testing.assert_array_equal(f["folds"],folds)
        oof=f["train_logits"]
        saved=f["dev_logits"]
    buf=np.full((len(ids),len(labels)),np.nan)
    for i in range(5):
        with np.load(out/f"train_fold{i}.npz") as f:
            np.testing.assert_array_equal(f["idx"],np.flatnonzero(folds==i))
            buf[f["idx"]]=f["logits"]
    np.testing.assert_array_equal(buf[~dev],oof)
    np.testing.assert_allclose(fit.nll(y[~dev,None],oof).mean(0),
                               [conf["oof_raw_nll"][k] for k in labels],atol=1e-12,rtol=0)
    assert np.allclose(np.linalg.norm(x,axis=1),1,atol=2e-6)
    a,b,y=a[dev],b[dev],y[dev]
    def features(c):
        assert set(c["anchor_id"].astype(str))==set(teacher)
        assert c["shape_names"].tolist()==names
        return transform(c,x[dev],tags[dev],shape[dev])
    with np.load(out/"bt_weights.npz") as c:
        assert int(c["model_count"])==len(models)
        z=np.column_stack([np.ones(len(y)),*features(c)])
        logits={}
        for k in labels:
            w=c[k+"_weights"]
            logits[k]=((w[a]-w[b])*z).sum(1)
        np.testing.assert_allclose(saved,np.column_stack(list(logits.values())),atol=1e-10,rtol=0)
    for k,coef in conf["calibration"].items():
        logits[k]=saved@np.array([coef[n] for n in labels])
    assert set(logits)==set(result["loss"])
    for k,v in logits.items():
        np.testing.assert_allclose(expit(v)+expit(-v),1,atol=1e-12)
        risk=-np.log(expit((2*y-1)*v)).mean()
        np.testing.assert_allclose(risk,result["loss"][k],atol=1e-12,rtol=0)
    if mixture:
        meta=read(out/"mixture.json")
        assert min(meta["holdout_scores"])==[meta["holdout"],meta["selected_k"],meta["selected_penalty"]]
        with np.load(out/"mixture_weights.npz") as c:
            tag,_,shape_dev,score=features(c)
            z=np.column_stack([np.ones(len(y)),tag,shape_dev,score])
            def prob(i,j):
                return np.mean([(softmax(z@c[f"w{l}"],axis=1)*expit(c[f"r{l}"][i]-c[f"r{l}"][j])).sum(1)
                                for l in range(2)],axis=0)
            p=prob(a,b)
            np.testing.assert_allclose(p+prob(b,a),1,atol=1e-12)
            risk=-np.log(np.where(y,p,1-p)).mean()
            np.testing.assert_allclose(risk,meta["dev_nll"],atol=1e-12,rtol=0)
    fit.dump_json(out/"model_index.json",dict(models=models,tag_order=SEVEN+EXTRA,shape_order=names,
                                              ten_order=list("KRMIFEGCVQ")))
    print("Reproduced",len(logits),"conditional scores, mixture =",mixture,"on",len(y),"votes.")
    return logits


if __name__=="__main__":
    with threadpool_limits(limits=1):
        verify(fit.load_data(),fit.OUT)
