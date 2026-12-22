"""Extract only scrubbed first prompts from the two locked coverage waves."""
from rate import ROOT, OUT, digest, AXES
import json,sys,random
import numpy as np
sys.path.insert(0,str(ROOT/"coverage_full"))
from common import OUT as W2, PRIOR, sheet, lines, read

def locked(path,s):
    value=s.encode("utf8")
    if path.exists():assert path.read_bytes()==value
    else:path.write_bytes(value)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,reps,hashes=sheet()
    assert hashes==read(W2/"annotations.json")["hashes"]
    candidates=np.flatnonzero(np.isfinite(reps["N"][:5000]).all(1)).tolist()
    assert len(candidates)==4979
    selected=random.Random(4643).sample(candidates,200)
    ids=[rows[j]["id"] for j in selected]
    assert len(set(ids))==200 and all(rows[j]["part"]=="train" for j in selected)
    mapping={v["id"]:v["prompt"] for p in list(W2.glob("batch_*.jsonl"))+list(PRIOR.glob("blind_*.jsonl")) for v in lines(p) if v["id"] in ids}
    assert set(mapping)==set(ids)
    keys={}
    meta=dict(sample_seed=4643,pool=len(candidates),n=200,first_wave=sum(j<1000 for j in selected),
        prompt_chars=sum(map(len,mapping.values())),jobs={},order_seeds={},rubric=digest(ROOT/"ten_dimensions"/"rubric.tsv"),
        protocol=digest(ROOT/"ten_dimensions"/"protocol.txt"),source=digest(W2/"annotations.json"))
    for i,tag in enumerate([a+b for a in "abc" for b in "123"]):
        seed=8731+137*i
        order=random.Random(seed).sample(ids,len(ids))
        job=OUT/(tag+".jsonl")
        locked(job,"".join(json.dumps({"i":i,"prompt":mapping[key]},ensure_ascii=False)+"\n" for i,key in enumerate(order,1)))
        meta["jobs"][tag]=digest(job)
        meta["order_seeds"][tag]=seed
        keys[tag]=order
    keyfile=OUT/"orders.json"
    locked(keyfile,json.dumps(dict(ids=ids,orders=keys))+"\n")
    meta["key_hash"]=digest(keyfile)
    locked(OUT/"manifest.json",json.dumps(meta,indent=2)+"\n")
    print(meta["pool"],len(ids),meta["first_wave"],meta["prompt_chars"])
if __name__=="__main__":main()
