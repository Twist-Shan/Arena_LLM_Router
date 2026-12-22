"""Check blinded AI ballots against frozen masks. Do not use vote data."""
import csv
import numpy as np
import json
from packets import AXES, ROOT, LOCAL, OPEN, OUT, mask, read, sha, sample, lines
HERE=ROOT/"difficulty_pilot"
NAMES=("N","NxD","N_D")

def dump(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf8")

def inputs():
    q,scores,keys=sample()
    paths=[HERE/"plan.json",HERE/"protocol.txt",LOCAL/"ten_dimensions/summary.json",OPEN/"questions.jsonl",OPEN/"sample_index.jsonl"]
    assert read(paths[0])["axes"]==AXES
    orig=read(paths[2])
    for c in "abc":
        prev=OPEN/f"ten_{c}.tsv"
        assert orig["hashes"][prev.name]==sha(prev)
        paths.append(prev)
    for row in orig["cases"]:
        assert ''.join(sorted(r)[1] if '?' not in r else '?' for r in zip(*row["codes"]))==scores[row["id"]]
    ids=list(scores)
    mat=[]
    for c in "abc":
        blind=OUT/f"blind_{c}.jsonl"
        src=OUT/f"ratings_{c}.tsv"
        paths.extend([blind,src])
        ballots=lines(blind)
        assert len(ballots)==100 and {k["id"]:(k["prompt"],k["mask"]) for k in ballots}=={
            k["id"]:(k["prompt"],mask(scores[k["id"]])) for k in q}
        rows={}
        for line in src.read_text(encoding="utf-8-sig").splitlines():
            key,code=line.strip().split("\t")
            assert key not in rows and len(code)==10 and set(code)<=set("01234?")
            assert mask(code)==mask(scores[key]),(key,c,code,scores[key])
            rows[key]=code
        assert set(rows)==set(ids)
        mat.append([[float(a) if a!="?" else np.nan for a in rows[k]] for k in ids])
    n=np.array([[float(a) if a!="?" else np.nan for a in s] for s in scores.values()])
    m=np.array(mat)
    d=np.median(m,axis=0)
    assert m.shape==(3,100,10) and (n>0).sum()==441 and np.isnan(n).sum()==9
    assert np.array_equal(d>0,n>0) and np.array_equal(np.isnan(d),np.isnan(n))
    r={"N":n/4,"NxD":(n*d)/16,"N_D":np.column_stack([n,d])/4}
    return ids,keys,n,m,d,r,{str(p.relative_to(ROOT)):sha(p) for p in paths}

def main():
    ids,keys,n,m,d,reps,hashes=inputs()
    def scores(v):
        return ["?" if np.isnan(s) else int(s) for s in v]
    with (OUT/"ratings.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["prompt_id"]+[f"{k}_{a}" for k in ("need","difficulty","product","DA","DB","DC") for a in AXES]+["disagreement_ge2"])
        for i,key in enumerate(ids):
            spread=np.ptp(m[:,i],axis=0)
            w.writerow([key]+[s for ar in (n[i],d[i],n[i]*d[i],*m[:,i]) for s in scores(ar)]+[''.join(k for k,b in zip(AXES,spread) if b>=2)])
    def desc(active,v):
        val=v[:,active]
        delta=np.ptp(val,axis=0)
        med=np.median(val,axis=0)
        return dict(applicable=int(active.sum()),all_same=int((delta==0).sum()),range_ge_2=int((delta>=2).sum()),
                    hist_1_to_4=[int((med==k).sum()) for k in range(1,5)],mean=float(med.mean()))
    result=dict(source="three AI passes, same model family",hashes=hashes,axes=AXES,
                counts=desc(n>0,m),per_dimension={k:desc(n[:,j]>0,m[:,:,j]) for j,k in enumerate(AXES)},
                na=int((n==0).sum()),unknown=int(np.isnan(n).sum()))
    dump(OUT/"labels.json",result)
    np.savez(OUT/"embeddings.npz",ids=np.array(ids),**reps)
    print(result["counts"],result["per_dimension"])

if __name__=="__main__":main()
