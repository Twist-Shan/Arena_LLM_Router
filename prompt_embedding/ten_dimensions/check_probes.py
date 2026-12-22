"""Check ordinal directional changes and selectivity on separate authored examples."""
from analyze import AXES, HERE, OUT, sha, csvdump
from prepare_probes import probes, shuffled, SEEDS
import json
import re
import numpy as np


def compare():
    tests=probes()
    assert sha(HERE/"probes.json")=="8f2dce6ee5cb8425f0f8313351ed97a4ffdd0978b40dea0d3135d462c0524b7e"
    ratings=np.full((len(SEEDS),len(tests),2,len(AXES)),np.nan)
    for r,letter in enumerate(SEEDS):
        with (OUT/f"probe_{letter}.jsonl").open(encoding="utf8") as f:
            shown=list(map(json.loads,f))
        batch=shuffled(letter)
        assert shown==[{"id":code,"prompt":s} for code,i,j,s in batch]
        raw=(OUT/f"scored_{letter}.tsv").read_text(encoding="utf-8-sig").splitlines()
        assert len(raw)==len(batch)
        for row,(code,i,j,_) in zip(raw,batch):
            key,values=row.split("\t")
            assert key==code and re.fullmatch(r"[0-4?]{10}",values)
            ratings[r,i,j,:]=[float(v) if v!="?" else np.nan for v in values]
    med=np.median(ratings,axis=0)
    def compact(xs):
        return "".join(str(int(v)) if np.isfinite(v) else "?" for v in xs)
    entries=[]
    table=[["目标","参照","原请求","变化后","原评分","变化后评分","目标变化","参照变化","目标至少升两级且参照至多变一级"]]
    for i,(a,b,s,t) in enumerate(tests):
        j,k=AXES.index(a),AXES.index(b)
        change=med[i,1]-med[i,0]
        assert np.isfinite(change[[j,k]]).all()
        da,db=int(change[j]),int(change[k])
        low,high=map(compact,med[i])
        ok=da>=2 and abs(db)<=1
        entries.append(dict(target=a,other=b,lo=s,hi=t,low=low,high=high,delta=da,other_delta=db,ok=ok))
        table.append([a,b,s,t,"评分 "+low,"评分 "+high,da,db,int(ok)])
        print(a,b,low,high,da,db,ok)
    csvdump("probe_cases.csv",table)
    report=dict(n=len(entries),increases=sum(e["delta"]>0 for e in entries),
        separated=sum(e["ok"] for e in entries),entries=entries,
        hashes={k:sha(OUT/f"scored_{k}.tsv") for k in SEEDS})
    print(report["increases"],report["separated"])
    (OUT/"probe_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return report


if __name__=="__main__":
    compare()
