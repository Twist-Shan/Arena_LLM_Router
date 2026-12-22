"""Recover the small literal-counting subset from local Arena training battles only."""
from pathlib import Path
import hashlib,sys,json,re
import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prepare import prompt_id,DEFAULT,REVISION,split
ROOT=HERE.parent/"local"
OUT=ROOT/"pass_rate_pilot"
PANEL=ROOT/"panel_all"

def target(s):
    t=s.strip().lower()
    if not re.fullmatch(r"[a-z'\".,?’‘“”?\-:! \t\n]{1,124}",t):return
    if not re.search(r"(?<![a-z])r(?:['’\-]?s)?(?![a-z])",t):return
    if not re.search(r"\b(?:many|much|may|count|number of|quante|times)\b",t):return
    m=re.search(r"\b(s[trawbery]{5,})\b(?:\s+have)?[ \t\n'”’\".?!]*$",t)
    if m and all(c in m[1] for c in "trby") and not re.search(r"strawberry|ascii|binary",t[:m.start()]):return m[1]

def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:yield json.loads(line)

def data():
    idx=list(lines(PANEL/"index.jsonl"))
    ids=[v["id"] for v in idx]
    assert len(set(ids))==len(ids)==29951
    p={}
    for sub in ("panel5000","panel_all","panel8"):
        p.update(json.loads((ROOT/sub/"blind.json").read_text(encoding="utf8"))["prompts"])
    assert set(p)==set(ids)
    with np.load(PANEL/"targets_29951.npz") as f:
        assert f["ids"].tolist()==ids and f["axes"].tolist()[4]=="F"
        scores=f["raw"][:,4]*4
    tasks={}
    for i,k in enumerate(ids):
        word=target(p[k])
        if word:
            key=idx[i]["key"]
            assert idx[i]["part"]=="train" and split(key)=="train" and prompt_id(p[k])==key
            tasks[key]=dict(prompt=k,word=word,need=float(scores[i]))
    votes={r["battle"]:r for r in lines(ROOT/"private"/"votes.jsonl") if r["split"]=="train"}
    assert len(votes)==31456 and len(set(r["id"] for r in votes.values()))==29951
    selected={k:r for k,r in votes.items() if r["id"] in tasks}
    assert len(tasks)==68
    return tasks,selected,votes

def answers():
    tasks,selected,_=data()
    found={}
    files=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    for path in files:
        meta=DEFAULT/".cache/huggingface/download/data"/(path.name+".metadata")
        if meta.exists():assert meta.read_text().splitlines()[0]==REVISION
        source=pq.ParquetFile(path)
        for g in range(source.num_row_groups):
            names=source.read_row_group(g,columns=["id"]).column(0).to_pylist()
            positions=[i for i,b in enumerate(names) if b in selected]
            if not positions:continue
            chat=source.read_row_group(g,columns=["full_conversation"]).column(0)
            for i in positions:
                battle=names[i]
                assert battle not in found
                found[battle]=True
                turn,=chat[i].as_py()
                key=selected[battle]["id"]
                text="\n".join(c["text"] for c in turn["user"]["content"])
                assert prompt_id(text)==key and target(text)==tasks[key]["word"]
                for side in ("a","b"):
                    content=turn["model_side_"+side]["content"]
                    assert all(c["type"]=="text" for c in content)
                    answer="\n".join(c["text"] for c in content)
                    aid=hashlib.sha256(("hint-7393|"+battle+"|"+side).encode()).hexdigest()[:16]
                    yield aid,battle,side,answer
    assert set(found)==set(selected)

def run():
    OUT.mkdir(exist_ok=True)
    rows=sorted(answers())
    assert len({a for a,*_ in rows})==len(rows)
    packed="".join(json.dumps({"id":aid,"answer":answer},ensure_ascii=False)+"\n" for aid,_,_,answer in rows)
    path=OUT/"blinded.jsonl"
    if path.exists():assert packed==path.read_text(encoding="utf8")
    else:path.write_text(packed,encoding="utf8")
    print("Blinded records",len(rows),"digest",hashlib.sha256(packed.encode()).hexdigest())

if __name__=="__main__":run()
