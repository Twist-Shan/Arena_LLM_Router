"""Robustness to selecting round 1 and locating the largest persistent disagreements."""
from itertools import combinations,product
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from rate import OUT,AXES,ROOT
from assemble import write,read
from agreement import compare,mean,summarize,SEED,REPS

def main():
    with np.load(OUT/"panel.npz") as data:
        s=data["scores"]
        models=data["models"].tolist()
        ids=data["ids"].tolist()
    m,r,n,d=s.shape
    assert (m,r,n,d)==(3,3,200,10)
    axes=list(AXES)
    rng=np.random.default_rng(SEED)
    counts=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=REPS)])
    multi=mean(s,axis=1)
    pairsA=((f"{models[i]}_{a+1}",f"{models[j]}_{b+1}",s[i,a],s[j,b]) for i,j in combinations(range(m),2) for a,b in product(range(r),repeat=2))
    pairsc=((models[i],models[j],multi[i],multi[j]) for i,j in combinations(range(m),2))
    across,raw=compare(pairsA,axes,counts)
    rep,pooled=compare(pairsc,axes,counts)
    compare_stats={"single_pairs_all_rounds":across,"mean_pairs":rep,"mean_minus_single":summarize(pooled-raw,axes)}
    # Does collapsing 0 and >0 hide disagreement about strength? At least one positive, and both positive.
    relevant=(s>0).astype(float)
    relevant[np.isnan(s)]=np.nan
    bpairs=((f"m{i+1}r{a+1}",f"m{j+1}r{b+1}",relevant[i,a],relevant[j,b]) for i,j in combinations(range(m),2) for a,b in product(range(r),repeat=2))
    binary,_=compare(bpairs,axes,counts)
    binary.pop("pairs")
    compare_stats["applies_binary"]=binary
    chosen=np.zeros((n,d),bool)
    largest=[]
    for num,k in enumerate(ids):
        for z,name in enumerate(axes):
            x=multi[:,num,z]
            if not np.isfinite(x).all() or not np.isfinite(s[:,:,num,z]).all(): continue
            spread=float(x.max()-x.min())
            largest.append((spread,k,name,z,num))
    largest.sort(key=lambda row:(-row[0],row[1],row[2]))
    per_axis={}
    selected=set()
    with (OUT/"disagreements.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["anonymous_id","dimension","spread",*models,"m1_scores","m2_scores","m3_scores","review20"])
        for delta,key,name,z,num in largest:
            pick=delta>=2 and len(selected)<20 and key not in selected and per_axis.get(name,0)<4
            if pick:
                selected.add(key)
                per_axis[name]=per_axis.get(name,0)+1
            out.writerow([key,name,round(delta,6),*np.round(multi[:,num,z],6),*[" ".join(str(int(v)) for v in values) for values in s[:,:,num,z]],int(pick)])
    compare_stats["review"]={"count":len(selected),"by_axis":per_axis,"eligible":len(largest),
                              "two_or_more":sum(row[0]>=2 for row in largest)}
    write(OUT/"diagnostics.json",compare_stats)
    print("Across all 27 pairs",across["overall"])
    print("Averaging minus single",compare_stats["mean_minus_single"]["overall"])
    print("Locations for review",compare_stats["review"])
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
