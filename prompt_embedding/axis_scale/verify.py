"""Independently replay probabilities, prompt policies and available raw first-turn matches."""
from collections import Counter
import csv,json
import numpy as np
from train import f,ROOT,OUT,codes
from prepare import DEFAULT,prompt_id,split,REVISION
from threadpoolctl import threadpool_limits
import pyarrow.parquet as pq

def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as s:return list(csv.DictReader(s))

def extra_coverage(switched):
    assert all(split(h)=="dev" for h in switched)
    files=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    c=Counter()
    observed=set()
    for item in files:
        meta=DEFAULT/".cache/huggingface/download/data"/(item.name+".metadata")
        if meta.exists():assert meta.read_text().splitlines()[0]==REVISION
        for batch in pq.ParquetFile(item).iter_batches(columns=["model_a","model_b","full_conversation.list.element.user"],batch_size=4096):
            for j,turns in enumerate(batch.column(2).to_pylist()):
                if not turns or len(turns)!=1:continue
                content=turns[0]["user"]["content"] or []
                if not all(d["type"]=="text" and isinstance(d["text"],str) for d in content):continue
                key=prompt_id("\n".join(d["text"] for d in content))
                if key not in switched:continue
                # Coverage audit only. No winners, answers or new model fits.
                observed.add(key)
                pair={batch.column(0)[j].as_py(),batch.column(1)[j].as_py()}
                options=switched[key]
                c["all"]+=1
                if pair==options:c["direct"]+=1
                if pair&options:c["either"]+=1
    assert len(observed)==len(switched)
    return dict(prompts=len(observed),single_turn_rows=c["all"],either=c["either"],direct=c["direct"])

def main():
    data=f.source()[0]
    dev=data[7]<0
    ids,a,b,y=[v[dev] for v in data[:4]]
    report=f.e.read(OUT/"report.json")
    rows=read("routes.csv")
    switches=read("switches.csv")
    with np.load(OUT/"dev.npz") as d,np.load(OUT/"mean_win.npz") as m,np.load(OUT/"model.npz") as weights, np.load(f.OUT/"base_-1.npz") as p:
        np.testing.assert_array_equal(ids,d["ids"].astype(str))
        models=m["models"]
        names=sorted({v[k] for v in map(json.loads,(ROOT/"local"/"private"/"votes.jsonl").read_text(encoding="utf8").splitlines()) if v["split"]=="train" for k in "ab"})
        np.testing.assert_array_equal(models,names)
        np.testing.assert_array_equal(m["prompts"].astype(str),[r["prompt_digest"] for r in rows])
        z=(p["need"]-weights["mu"])/weights["sd"]
        mult=1+np.tanh((weights["scalar"][0]+z@weights["scalar"][1:])/2)
        diff=p["current_coef"][a,-10:]-p["current_coef"][b,-10:]
        for k in ("fixed","axis","combined"):
            W=weights[k]
            gate=1+np.tanh((W[0]+z@W[1:])/2)
            np.testing.assert_allclose(gate,d["gate_"+k],atol=1e-12,rtol=0)
            v=p["current"]+np.sum((gate-1)*p["need"]/p["need_scale"]*diff,1)
            np.testing.assert_allclose(v if k=="axis" else v*mult,d[k],atol=1e-10,rtol=0)
        for k,score in report["metrics"].items():
            probs=1/(1+np.exp(-d[k]))
            nll=-np.mean(y*np.log(probs)+(1-y)*np.log1p(-probs))
            np.testing.assert_allclose(nll,score["nll"],atol=1e-12,rtol=0)
            assert [r[k] for r in rows]==models[m[k].argmax(1)].tolist()
            totals=Counter(r[k] for r in rows)
            assert all(totals[r["model"]]==int(r[k]) for r in read("share.csv"))
        order=np.argsort(-m["scalar"],axis=1)
        new=np.argmax(m["combined"],axis=1)
        changed=order[:,0]!=new
        gap=(np.max(m["scalar"],axis=1)-np.sort(m["scalar"],axis=1)[:,-2])*100
        bins=np.array([0,.25,.5,1,2,4,np.inf])
        den=np.histogram(gap,bins)[0]
        num=np.histogram(gap[changed],bins)[0]
        with (OUT/"margin.csv").open("w",encoding="utf-8-sig",newline="") as s:
            writer=csv.writer(s)
            writer.writerow(["min_pp","max_pp_exclusive","prompts","changed","rate"])
            writer.writerows(zip(bins,bins[1:],den,num,num/den))
    pairs={r["prompt_digest"]:{r["previous"],r["new"]} for r in switches}
    assert pairs=={r["prompt_digest"]:{r["scalar"],r["combined"]} for r in rows if r["scalar"]!=r["combined"]}
    assert len(pairs)==report["routing"]["combined minus scalar"]["top1_changed"]==int(changed.sum())
    assert int((order[changed,1]==new[changed]).sum())==report["routing"]["combined minus scalar"]["from_runner_up"]
    result=extra_coverage(pairs)
    result["gemini_25_pro_version_switches"]=sum(all(n.startswith("gemini-2.5-pro") for n in pair) for pair in pairs.values())
    result["switches_collapse_these_versions"]=len(pairs)-result["gemini_25_pro_version_switches"]
    result["models"]=len(names)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("Verified 5 losses and policies",result)
if __name__=="__main__":
    with threadpool_limits(1):main()
