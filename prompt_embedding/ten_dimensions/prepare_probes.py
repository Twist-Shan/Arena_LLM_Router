"""Generate prompt-only files for the authored contrast set using unrelated order seeds."""
from analyze import HERE, OUT, json
import random
from hashlib import sha256

SEEDS = dict(a=5867,b=8521,c=4297)


def probes():
    return json.loads((HERE/"probes.json").read_text(encoding="utf8"))


def shuffled(key):
    rows = [(i,j,s) for i,(_,_,a,b) in enumerate(probes()) for j,s in enumerate((a,b))]
    random.Random(SEEDS[key]).shuffle(rows)
    return [(f"T{k:02}",*v) for k,v in enumerate(rows,1)]


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    tests=probes()
    assert len(set(s for row in tests for s in row[2:]))==2*len(tests)
    for key in SEEDS:
        text="".join(json.dumps(dict(id=t,prompt=s),ensure_ascii=False)+"\n" for t,i,j,s in shuffled(key))
        (OUT/f"probe_{key}.jsonl").write_text(text,encoding="utf8")
    print(len(tests),sha256((HERE/"probes.json").read_bytes()).hexdigest())
