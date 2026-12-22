"""Exploratory question: which ten-axis teacher labels are predictable from text vectors alone?"""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits

LOCAL=Path(__file__).resolve().parents[1]/"local"
OUT=LOCAL/"embedding_pilot"
SEED=3917
REPEATS=20


def run():
    ref=json.loads((LOCAL/"ten_dimensions/summary.json").read_text(encoding="utf8"))
    items=json.loads((LOCAL/"ten_dimensions/probe_report.json").read_text(encoding="utf8"))["entries"]
    with (LOCAL/"open100/sample_index.jsonl").open(encoding="utf8") as f:
        lookup={r["id"]:r["sha256"] for r in map(json.loads,f)}
    codes={v["id"]:v["score"] for v in ref["cases"] if "?" not in v["score"]}
    assert len(codes)==99 and ref["axes"]=="KRMIFEGCVQ"
    with np.load(OUT/"first_prompt.npz",allow_pickle=False) as data:
        index={k.decode():j for j,k in enumerate(data["keys"])}
        positions=[index[lookup[k]] for k in codes]
        X=data["vectors"][positions].astype(np.float64)
        lengths=data["tokens"][positions]
        pairs=data["probes"].astype(np.float64)
        assert data["probe_tokens"].max()<=128 and len(pairs)==len(items)
    raw=np.asarray([[int(s) for s in codes[k]] for k in codes])
    y=(raw[:,:,None]>=np.arange(1,5)).astype(float)
    n,d,_=y.shape
    base=np.zeros(d)
    error={a:np.zeros(d) for a in [1.,0.1,10.]}
    rand=np.random.default_rng(SEED)
    for rep in range(REPEATS):
        for test in np.array_split(rand.permutation(n),5):
            fit=np.ones(n,dtype=bool)
            fit[test]=False
            center=X-X[fit].mean(0)
            prior=y[fit].mean(0)
            base+=((y[test]-prior)**2).sum(axis=(0,2))
            gram=center[fit]@center[fit].T
            cross=center[test]@center[fit].T
            rhs=(y[fit]-prior).reshape(fit.sum(),-1)
            for alpha,err in error.items():
                sol=np.linalg.solve(gram+alpha*np.eye(len(gram)),rhs)
                pred=prior+(cross@sol).reshape(len(test),d,4)
                pred=np.clip(np.sort(pred,axis=2)[:,:,::-1],0.,1.)
                err+=((y[test]-pred)**2).sum(axis=(0,2))
    result=dict(n=n,truncated=int((lengths>128).sum()),seed=SEED,repeats=REPEATS,
            skill={str(a):dict(zip(ref["axes"],(1-err/base).tolist())) for a,err in error.items()},
            authored=[dict(pair=i+1,axis=t["target"],change=t["delta"],cosine=float(x[0]@x[1]))
                      for i,(t,x) in enumerate(zip(items,pairs))])
    (OUT/"ten_axis.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result["n"],result["truncated"],result["skill"])


if __name__=="__main__":
    with threadpool_limits(limits=1): run()
