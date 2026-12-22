"""Sensitivity analysis after actual independent human exports. No edits to source labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import fit
import build_review as review
from verify import verify, read


def blend(teacher,keys,plan,reviews):
    out={k:v.copy() for k,v in teacher.items()}
    counts=dict(skipped_incomplete=0,unknown=0,disagreement=0,used=0,changed=0)
    for code,item in plan["mapping"].items():
        pid=keys[item["id"]]
        if pid not in out:
            counts["skipped_incomplete"]+=1
            continue
        for j in range(len(review.AXES)):
            scored=[int(rows[code][j]) for rows in reviews.values() if code in rows and rows[code][j]!="?"]
            if not scored:
                counts["unknown"]+=1
            elif max(scored)-min(scored)>=2:
                counts["disagreement"]+=1
            else:
                val=(teacher[pid][j]+np.median(scored)/4)/2
                counts["used"]+=1
                counts["changed"]+=int(val!=teacher[pid][j])
                out[pid][j]=val
    return out,counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exports",nargs="+",type=Path)
    args=p.parse_args()
    base=fit.OUT
    page,plan,cases=review.build()
    review.check(plan==read(base/"review_plan.json") and page.encode()==(base/"review.html").read_bytes(),
                 "Review page or plan changed")
    result=review.compare(args.exports,plan,cases)
    refit(result,plan,base,"human")


def refit(result,plan,base,source):
    review.check(source in ("human","simulated_ai") and result.get("source","human")==source,
                 "Source mismatch")
    raw=result["raw_scores"]
    review.check(not any(result["missing"].values()),"Complete the 20 prompts per reviewer. Use build_review.py to inspect partial batches.")
    with (review.OPEN/"sample_index.jsonl").open(encoding="utf8") as f:
        keys={v["id"]:v["sha256"] for v in map(json.loads,f)}
    data=fit.load_data()
    before=verify(data,base)
    labels,counts=blend(data[8],keys,plan,raw)
    print("Source",source,len(raw),counts,flush=True)
    if not counts["changed"]:
        print("No teacher values changed. No refit needed.")
        return
    dest=base/(source+"_"+review.digest(review.encode(result))[:12])
    dest.mkdir(exist_ok=False)
    fit.dump_json(dest/"comparison.json",result)
    revised=(*data[:8],labels,data[9])
    fit.OUT=dest
    try:
        fit.run(revised,controls=base)
        after=verify(revised,dest,mixture=False)
    finally:
        fit.OUT=base
    dev=data[7]<0
    paired={}
    # Refit and recalibrate on exactly the same training folds. Match the dev rows.
    for name in ("stack","plus_both","no_judge_stack"):
        u,v=before[name],after[name]
        if name=="no_judge_stack":
            np.testing.assert_allclose(u,v,atol=1e-7,rtol=0)
        losses=fit.compare_two(data[0][dev],data[3][dev],u,v)
        paired[name]=losses
    fit.dump_json(dest/"changes.json",dict(source=source,counts=counts,after_minus_before=paired))
    print(dest,paired)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
