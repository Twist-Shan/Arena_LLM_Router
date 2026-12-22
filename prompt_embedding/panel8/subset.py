"""Paired comparison of the three judges in the original proposal and the full panel."""
from evaluate import DEFAULT,read,fit,np,intervals,threadpool_limits,dump,sha

def run():
    main=DEFAULT/"evaluation"
    subset=DEFAULT/"evaluation_m3_r5"
    a,b=[read(p/"loss.json") for p in [main,subset]]
    assert a['panel_sha256']==b['panel_sha256']==sha(DEFAULT/"panel.npz")
    assert a["rounds"]==b["rounds"]==5 and list(a["models"].values())[:3]==list(b["models"].values())
    data=fit.load_data()
    dev=data[7]<0
    ids,y=data[0][dev],data[3][dev]
    _,idx=np.unique(ids,return_inverse=True)
    def losses(path,report):
        with np.load(path/"loss_predictions.npz") as f:
            np.testing.assert_array_equal(f["dev_id"],ids.astype("S64"))
            out={k:fit.nll(y,f[k]) for k in ("all_mean","all_mean3","shared")}
            out["across_avg"]=np.mean([fit.nll(y,f[k]) for k in report["loss_averages"]["across_avg"]],0)
            for k,v in out.items():
                np.testing.assert_allclose(v.mean(),report["loss"][k],atol=1e-12,rtol=0)
            return out
    x,z=losses(main,a),losses(subset,b)
    np.testing.assert_allclose(x["shared"],z["shared"])
    comparisons=[("across_avg","across_avg"),("all_mean3","all_mean3"),("all_mean","all_mean"),("across_avg","all_mean")]
    values=[z[k]-x[q] for k,q in comparisons]
    ci=intervals(idx,np.bincount(idx),values)
    result={f"three.{k} minus eight.{q}":{"delta":float(v.mean()),"ci":c.tolist()} for (k,q),v,c in zip(comparisons,values,ci)}
    print(result)
    dump(subset/"vs_eight.json",result)
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
