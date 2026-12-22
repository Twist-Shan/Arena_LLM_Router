"""Only uses archived answers for a retrospective diagnostic. Never trains on test or development data."""
import hashlib, csv, json
from collections import defaultdict,Counter
from statistics import mean
import numpy as np
from extract import HERE,OUT,answers,data,lines

def extract_values():
    path=OUT/"blinded.jsonl"
    assert hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()=="7bb42835e777feabf017001ac6dddad74f534f8cc3a46425bf6fd328d67a13c0"
    blind=list(lines(path))
    values=[]
    for line in (HERE/"counts.txt").read_text().splitlines():
        first,*v=line.split()
        assert int(first)==len(values) and len(v)==10
        values.extend(v)
    assert len(values)==len(blind)==170
    for i,(aid,b,side,text) in enumerate(sorted(answers())):
        assert blind[i]==dict(id=aid,answer=text)
        assert (values[i]=="empty")== (not text.strip())
        assert values[i].isdigit() or values[i] in ("empty","off_target")
        yield aid,b,side,values[i]

def stats(rows):
    by=defaultdict(list)
    for r in rows:by[r["prompt"]].append(r)
    freq=[mean(t["passed"] for t in v) for v in by.values()]
    rate=mean(freq)
    return dict(prompts=len(by),answers=len(rows),models=len(set(r["model"] for r in rows)),
        need=mean(v[0]["need"] for v in by.values()),pass_count=sum(r["passed"] for r in rows),
        answer_weighted_pass=mean(r["passed"] for r in rows),prompt_weighted_pass=rate,
        estimated_failure=1-rate,one_battle=sum(len(v)==2 for v in by.values()))

def compare(rows):
    first=[r for r in rows if r["word"]=="strawberry"]
    second=[r for r in rows if r["word"]!="strawberry"]
    if not first or not second:return
    return {k:stats(group) for k,group in zip(("standard","modified"),(first,second))}

def both(rows):
    by=defaultdict(list)
    for r in rows:by[r["battle"]].append(r)
    counts=Counter()
    for battle,pair in by.items():
        assert len(pair)==2 and sum(r["win"] for r in pair)==1
        good=sum(v["passed"] for v in pair)
        counts[("neither","one","both")[good]]+=1
        if good==1:counts["correct_selected"]+=sum(v["passed"]*v["win"] for v in pair)
    return dict(counts)

def intervals(rows,shared):
    # Descriptive only. These resamples do not capture dependence on repeated words.
    rng=np.random.default_rng(7393)
    def avg(group,unit):
        cells=defaultdict(list)
        for r in group:cells[r[unit]].append(r["passed"])
        return np.array([mean(cells[k]) for k in sorted(cells)])
    def resample(v):return rng.choice(v,size=(10000,len(v))).mean(axis=1)
    x=[r for r in rows if r["word"]=="strawberry"]
    y=[r for r in rows if r["word"]!="strawberry"]
    a,b=avg(x,"prompt"),avg(y,"prompt")
    c,d=[avg([r for r in group if r["model"] in shared],"model") for group in [x,y]]
    assert len(c)==len(d)==len(shared)
    return {"modified_minus_standard":float(b.mean()-a.mean()),
            "prompt_resample":np.quantile(resample(b)-resample(a),[.025,.975]).tolist(),
            "common_model_change":float((d-c).mean()),
            "paired_model_resample":np.quantile(resample(d-c),[.025,.975]).tolist()}

def main():
    tasks,sel,votes=data()
    all_counts=Counter(t["id"] for t in votes.values())
    rows=[]
    for aid,b,side,count in extract_values():
        v=sel[b]
        task=tasks[v["id"]]
        exact=task["word"].count("r")
        assert exact==sum(c=="r" for c in task["word"])
        passed=int(count==str(exact))
        rows.append(dict(**task,answer_id=aid,expected=exact,reported=count,passed=passed,
                         model=v[side],win=int((side=="a")==bool(v["y"])),battle=b))
    assert len(rows)==2*len(sel) and set(t['prompt'] for t in tasks.values())=={r['prompt'] for r in rows}
    result=dict(train_votes=len(votes),train_prompts=len(all_counts),single=sum(n==1 for n in all_counts.values()),
                original=compare(rows),pair_outcomes=both(rows),
                by_need={str(round(n,5)):compare([r for r in rows if r['need']==n]) for n in sorted({r["need"] for r in rows})},
                alt_interpretation=compare([dict(r,passed=int(r["expected"]==3)) if r['reported']=='off_target' else r for r in rows]),
                no_empty=compare([r for r in rows if r["reported"]!="empty"]))
    shared=sorted(set(r["model"] for r in rows if r["word"]=="strawberry")&
                  set(r["model"] for r in rows if r["word"]!="strawberry"))
    result["common_models"]=dict(n=len(shared))
    result["descriptive_intervals"]=intervals(rows,shared)
    for k,regular in [("standard",True),("modified",False)]:
        obs=[r for r in rows if (r["word"]=="strawberry")==regular and r["model"] in shared]
        result["common_models"][k]=dict(n=len(obs),model_weighted=mean(
            mean(r["passed"] for r in obs if r["model"]==m) for m in shared))
    result["without_most_repeated"]=compare([r for r in rows if r["word"]!="strrawberry"])
    (OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    with (OUT/"answers.csv").open("w",encoding="utf-8-sig",newline="") as f:
        cols=["prompt","word","need","answer_id","expected","reported","passed"]
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore")
        w.writeheader();w.writerows(sorted(rows,key=lambda r:r["prompt"]))
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
