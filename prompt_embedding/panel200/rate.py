"""Prompt-only scorer interface. Each file has a disjoint randomized ordering."""
from pathlib import Path
import sys, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"local"/"panel200"
AXES="KRMIFEGCVQ"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(tag):
    assert tag in [a+b for a in "abc" for b in "123"]
    f=OUT/(tag+".jsonl")
    assert digest(f)==json.loads((OUT/"manifest.json").read_text(encoding="utf8"))["jobs"][tag]
    items=[json.loads(l) for l in f.read_text(encoding="utf8").split("\n") if l]
    assert len(items)==200 and all(set(x)=={"i","prompt"} and x["i"]==i for i,x in enumerate(items,1))
    return items
def show(tag,first,last,left=0,right=None):
    for q in load(tag)[first-1:last]:
        s=q["prompt"]
        print(f'{q["i"]:03d} ({len(s)}) {s[left:right]}')
def expand(code):
    if code in ("0","-"):return "0"*10
    if len(code)==10 and set(code)<=set("01234?"):return code
    s=list("0"*10)
    assert len(code)%2==0 and len(code)>0,code
    for k,n in zip(code[0::2],code[1::2]):
        assert k in AXES and n in "1234?" and s[AXES.index(k)]=="0",code
        s[AXES.index(k)]=n
    return "".join(s)
def save(tag,source):
    load(tag)
    lines={}
    for line in source.strip().splitlines():
        if not line.strip():continue
        start,*codes=line.split()
        for j,code in enumerate(codes,int(start)):
            assert j not in lines and 1<=j<=200,(j,code)
            lines[j]=expand(code)
    file=OUT/(tag+".tsv")
    old={}
    if file.exists():
        for line in file.read_text(encoding="utf8").splitlines():
            no,code=line.split("\t")
            old[int(no)]=code
    for j,code in lines.items():
        assert j not in old or old[j]==code,(j,old.get(j),code)
        old[j]=code
    assert sorted(old)==list(range(1,len(old)+1)),"Scores must be contiguous from 1"
    raw="".join(f"{j:03d}\t{old[j]}\n" for j in sorted(old))
    file.write_bytes(raw.encode())
    assert file.read_text(encoding="utf8")==raw
    print(tag,"total",len(old),"of 200")
if __name__=="__main__":
    if sys.argv[2]=="save": save(sys.argv[1],sys.stdin.read())
    else: show(sys.argv[1],*map(int,sys.argv[2:]))
