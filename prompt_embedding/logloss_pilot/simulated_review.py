"""Evaluate a simulated AI reviewer separately. The human import still rejects this file."""
from threadpoolctl import threadpool_limits
import build_review as review
from after_review import read,refit

def validate():
    base=review.OUT
    page,plan,cases=review.build()
    review.check(plan==read(base/"review_plan.json") and page.encode()==(base/"review.html").read_bytes(),
                 "Review page or plan changed")
    path=base/"simulated_ai_01.jsonl"
    sha=review.digest(path.read_bytes())
    review.check(sha=="8ef3fb2b1a19e0830d8c6047281cdc2d05fa5a7a95ff7669acc9bdca8a6ca24f","Simulated scores changed")
    name,s=review.read_export(path,plan,expected_source="simulated_ai")
    try:
        review.read_export(path,plan)
    except ValueError:
        pass
    else:
        raise AssertionError("Simulated data passed human validation")
    mapping=plan["mapping"]
    review.check(set(mapping)==set(s),"Incomplete batch")
    old={t:cases[r["id"]]["score"] for t,r in mapping.items()}
    groups={}
    for key in ("all","targeted","random"):
        keys=[t for t,r in mapping.items() if key in ("all",r["group"])]
        groups[key]={"n":len(keys),"pooled":review.metrics([(a,b) for t in keys for a,b in zip(s[t],old[t])]),
            "per_dim":{k:review.metrics([(s[t][j],old[t][j]) for t in keys])
                       for j,k in enumerate(review.AXES)}}
    comparison=dict(source="simulated_ai",batch_id=plan["batch_id"],axes=review.AXES,sha256=sha,
                    raw_scores={name:s},missing={name:[]},previous_median=old,groups=groups)
    return comparison,plan

def main():
    comparison,plan=validate()
    dest=review.OUT/("simulated_ai_"+review.digest(review.encode(comparison))[:12])
    if (dest/"changes.json").exists():
        review.check(read(dest/"comparison.json")==comparison,"Previous comparison differs")
        print(dest,read(dest/"changes.json"))
        return
    print(dest,comparison["groups"]["all"]["pooled"],flush=True)
    refit(comparison,plan,review.OUT,"simulated_ai")

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
