"""Align each independent anonymous job back to the sampled prompts. No user text exported."""
import csv,json
from pathlib import Path
import numpy as np
from rate import ROOT, OUT, AXES, load, digest

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
def main():
    plan=read(HERE/"plan.json")
    manifest=read(OUT/"manifest.json")
    orders=read(OUT/"orders.json")
    assert manifest["key_hash"]==digest(OUT/"orders.json")
    assert manifest["rubric"]==digest(ROOT/"ten_dimensions"/"rubric.tsv")
    assert manifest["protocol"]==digest(ROOT/"ten_dimensions"/"protocol.txt")
    ids=orders["ids"]
    assert len(ids)==len(set(ids))==200
    ix={k:i for i,k in enumerate(ids)}
    models=list(plan["judges"].values())
    scores=np.full((len(models),plan["rounds"],len(ids),10),np.nan)
    hashes={}
    contents={}
    for i,key in enumerate(plan["judges"]):
        for j in range(plan["rounds"]):
            tag=key+str(j+1)
            texts=load(tag)
            order=orders["orders"][tag]
            assert len(order)==len(ids) and set(order)==set(ids)
            p=OUT/(tag+".tsv")
            hashes[tag]=digest(p)
            lines=p.read_text(encoding="utf-8-sig").splitlines()
            assert len(lines)==len(ids),tag
            for n,(item,line,k) in enumerate(zip(texts,lines,order),1):
                assert contents.setdefault(k,item["prompt"])==item["prompt"]
                no,raw=line.split("\t")
                assert int(no)==n and len(raw)==10 and set(raw)<=set("01234?")
                scores[i,j,ix[k]]=[np.nan if v=="?" else int(v) for v in raw]
    assert len(contents)==200
    all_complete=np.isfinite(scores).all(axis=(0,1,3))
    np.savez(OUT/"panel.npz",scores=scores,models=np.array(models),ids=np.array(ids),axes=np.array(list(AXES)))
    with (OUT/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["anonymous_id","model","round","in_common_set",*AXES])
        for n,k in enumerate(ids):
            for i,name in enumerate(models):
                for j in range(plan["rounds"]):
                    w.writerow([k,name,j+1,int(all_complete[n]),*["?" if not np.isfinite(x) else int(x) for x in scores[i,j,n]]])
    def means(x,axis):
        total=np.nansum(x,axis=axis)
        return np.divide(total,np.isfinite(x).sum(axis=axis),out=np.full_like(total,np.nan),where=np.isfinite(x).sum(axis=axis)>0)
    pooled=means(scores,(0,1))
    within=means(scores,1)
    with (OUT/"means.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["anonymous_id","in_common_set",*AXES,*[name+"_"+k for name in models for k in AXES]])
        for n,k in enumerate(ids):
            w.writerow([k,int(all_complete[n]),*["?" if not np.isfinite(x) else format(x,'.6f') for x in np.r_[pooled[n],within[:,n].ravel()]]])
    report=dict(jobs=hashes,manifest=digest(OUT/"manifest.json"),plan=digest(HERE/"plan.json"),panel=digest(OUT/"panel.npz"),
                missing_by_job=np.isnan(scores).sum((2,3)).tolist(),complete=int(all_complete.sum()),models=models)
    write(OUT/"ratings.json",report)
    print("Checked",scores.shape,"complete:",report["complete"],report["missing_by_job"])
if __name__=="__main__":main()
