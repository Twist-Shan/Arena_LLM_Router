"""Analyze the saved four anonymous, same-model sessions and hidden paired checks."""
from collections import Counter
import csv
import json
from statistics import mean
from prepare_pilot import ROOT, DEST, SEEDS, shuffled

DIMS="FEIC"


def decode(session):
    rows=(ROOT/"ratings"/(session+".txt")).read_text(encoding="utf8").splitlines()
    items=shuffled(session)
    assert len(rows)==len(items)==56
    values={}
    inconsistent=0
    for n,((key,prompt),line) in enumerate(zip(items,rows),1):
        idx,*fields=line.split()
        assert len(fields)==4 and int(idx)==n
        cells=[]
        for code in fields:
            if session[0]=="t":
                assert len(code)==4 and set(code)<=set("01")
                inconsistent += int("01" in code)
                cells.append(code.count("1"))
            else:
                assert code in ("0","1","2","3","4")
                cells.append(int(code))
        values[key]=cells
    return values,inconsistent


def agreement(pairs):
    differences=[abs(a-b) for a,b in pairs]
    return dict(n=len(pairs),exact=differences.count(0),mean_abs=mean(differences) if pairs else None,
                gap_ge_two=sum(x>=2 for x in differences),both_zero=pairs.count((0,0)))


def evaluate():
    runs={s:decode(s) for s in SEEDS}
    score={s:d[0] for s,d in runs.items()}
    real=sorted(k for k in score["d1"] if k.startswith("q"))
    assert len(real)==20
    anchors=json.loads((ROOT/"anchors.json").read_text(encoding="utf8"))
    results=dict(inconsistent={s:x[1] for s,x in runs.items() if s[0]=="t"})
    for method in ("d","t"):
        a,b=[score[method+k] for k in "12"]
        stats={}
        for label,ds in [("all",range(4))]+[(d,[i]) for i,d in enumerate(DIMS)]:
            pairs=[(a[q][d],b[q][d]) for q in real for d in ds]
            stats[label]=agreement(pairs)
        stats["counts"]=dict(Counter(z for q in real for z in a[q]+b[q]))
        stats["any_nonzero"]=agreement([(a[q][d],b[q][d]) for q in real for d in range(4)
                                       if any(m[q][d] for m in score.values())])
        stats["check_examples"]=[]
        for i,(dim,*_) in enumerate(anchors):
            d=DIMS.index(dim)
            lo,hi,par=[(a[f"s{i:02}{k}"][d]+b[f"s{i:02}{k}"][d])/2 for k in "LHP"]
            stats["check_examples"].append([dim,lo,hi,par])
        ex=stats["check_examples"]
        stats["raised"]=sum(h>l for _,l,h,p in ex)
        stats["same_reworded"]=sum(h==p for _,l,h,p in ex)
        stats["mean_raised"]=mean(h-l for _,l,h,p in ex)
        stats["mean_reworded_gap"]=mean(abs(h-p) for _,l,h,p in ex)
        results[method]=stats
    detail=[]
    for q in real:
        for i,dim in enumerate(DIMS):
            vals={s:a[q][i] for s,a in score.items()}
            detail.append(dict(item=q,dimension=dim,**vals,
                               span=max(vals.values())-min(vals.values()),
                               method_gap=abs(vals["d1"]+vals["d2"]-vals["t1"]-vals["t2"])/2))
    detail.sort(key=lambda z:(-z["span"],-z["method_gap"],z["item"]))
    results["review"]=[z for z in detail if z["span"]>=2]
    # Descriptive checks only. The cutoffs were explored on these 20 items.
    results["cutoffs"]={}
    for cut in range(1,5):
        crossed=lambda z,keys: min(z[k] for k in keys)<cut<=max(z[k] for k in keys)
        results["cutoffs"][str(cut)]=dict(
            d_disagree=sum(crossed(z,("d1","d2")) for z in detail),
            t_disagree=sum(crossed(z,("t1","t2")) for z in detail),
            all_positive=sum(min(z[k] for k in SEEDS)>=cut for z in detail),
            all_negative=sum(max(z[k] for k in SEEDS)<cut for z in detail),
            disputed=[[z["item"],z["dimension"]] for z in detail if crossed(z,SEEDS)])
    with (DEST/"rating_detail.csv").open("w",encoding="utf-8",newline="") as fout:
        w=csv.DictWriter(fout,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    (DEST/"rating_summary.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(json.dumps(results,ensure_ascii=False))
    return results


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    evaluate()
