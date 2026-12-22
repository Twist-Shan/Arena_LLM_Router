"""Utility for human-readable blind viewing and writing compact manually assigned scores."""
import sys,re,json,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]/"local"/"coverage_pilot"
AXES="KRMIFEGCVQ"
def load(group):
    f=BASE/f"blind_{group}.jsonl"
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((BASE/"lock.json").read_text())["files"][f.name]
    return list(map(json.loads,f.read_text(encoding="utf8").splitlines()))
def expand(s):
    if s=="?":return "?"*9+"4","?"*9+"1"
    if '/' in s:
        n,d=s.split("/")
        assert len(n)==10 and all(c in "01234?" for c in n)
        if len(d)!=10:
            assert len(d)==sum(v in '1234' for v in n)
            it=iter(d)
            d="".join(next(it) if c in '1234' else c for c in n)
    else:
        n=d="0"*10
        parts=re.findall(r"([KRMIFEGCVQ])([1-4])([1-4])",s)
        assert parts and len(s)==3*len(parts) and len({k for k,_,_ in parts})==len(parts),s
        n,d=list(n),list(d)
        for k,v,w in parts:n[AXES.index(k)]=v;d[AXES.index(k)]=w
        n,d="".join(n),"".join(d)
    assert len(n)==len(d)==10 and all((i==j and i in "?0") or (i in "1234" and j in "1234") for i,j in zip(n,d))
    return n,d
def save(group,source):
    keys={r["id"] for r in load(group)}
    rows={}
    for line in source.strip().splitlines():
        if not line.strip():continue
        num,entries=line.split(maxsplit=1)
        for j,s in enumerate(entries.strip().split(),int(num)):
            key=f"{group}{j:03}"
            try:n,d=expand(s)
            except Exception:raise ValueError((key,s))
            assert key in keys and key not in rows,key
            rows[key]=(n,d)
    assert set(rows)==keys,sorted(keys-set(rows))
    p=BASE/f"scores_{group}.tsv"
    data="".join(f"{k}\t{rows[k][0]}\t{rows[k][1]}\n" for k in sorted(rows))
    if p.exists():assert p.read_text(encoding="utf8")==data
    else:p.write_bytes(data.encode())
    assert len(p.read_text(encoding="utf8").splitlines())==100
    print("Checked",group,len(rows))
def show(group,first=1,last=100,start=0,end=None):
    for r in load(group)[first-1:last]:
        s=r["prompt"]
        print(f'{r["id"]} ({len(s)}) {s[start:end]}')
if __name__=="__main__":show(sys.argv[1],*map(int,sys.argv[2:]))
