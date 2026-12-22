"""Blind display and compact judgment interface. Contains no automated scoring rules."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"coverage_pilot"))
from score import expand,AXES
OUT=ROOT/"local"/"coverage_full"
def load(g):
    p=OUT/f"batch_{int(g):02}.jsonl"
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((OUT/"lock.json").read_text())["files"][p.name]
    return [json.loads(line) for line in p.read_text(encoding="utf8").split("\n") if line]
def s(g,i=1,j=100,left=0,right=None):
    for k,r in enumerate(load(g)[i-1:j],i):
        q=r['prompt']
        print(f"{k} ({len(q)}) {q[left:right]}")
def save(g,source):
    rows=load(g)
    codes={}
    start=1
    if isinstance(source,list):source="\n".join(source)
    for line in source.strip().splitlines():
        entries=line.strip().split()
        if not entries:continue
        if entries[0].isdigit() and len(entries[0])<=3:
            start=int(entries.pop(0))
        for t in entries:
            if t in ("0","-"):t="0000000000/0000000000"
            try:n,d=expand(t)
            except Exception as e:raise ValueError((g,start,t)) from e
            assert start not in codes and start<=len(rows),(g,start,t)
            codes[start]=n+"\t"+d
            start+=1
    assert set(codes)==set(range(1,len(rows)+1)),sorted(set(range(1,len(rows)+1))-set(codes))
    data="".join(row["id"]+"\t"+codes[i]+"\n" for i,row in enumerate(rows,1))
    f=OUT/f"labels_{int(g):02}.tsv"
    if f.exists():assert f.read_text(encoding="utf8")==data
    else:f.write_bytes(data.encode())
    assert f.read_text(encoding="utf8")==data
    print("Saved",g,len(codes))
w=save
if __name__=="__main__":s(*map(int,sys.argv[1:]))
