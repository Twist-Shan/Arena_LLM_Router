"""Extend the frozen training prefix and cover every remaining dev prompt."""
from pathlib import Path
import sys,random,json,re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"coverage_pilot"))
from draw import OUT as PRIOR,LOCAL,DEFAULT,REVISION,sha,records,scrub,dump_lines,dump_json,split,prompt_id,pq
OUT=LOCAL/"coverage_full"
SEEDS=[8653,3907]
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=json.loads((PRIOR/"lock.json").read_text())
    assert all(sha(PRIOR/f)==s for f,s in lock["files"].items())
    old=records(PRIOR/"index.jsonl")
    taken={r["key"] for r in old}
    assert len(taken)==1300
    reserved={r["id"] for s in ["calibration","audit"] for r in records(LOCAL/(s+".jsonl"))}
    with (LOCAL/"private"/"votes.jsonl").open(encoding="utf8") as f:
        votes={row["battle"]:row["id"] for row in map(json.loads,f) if row["split"] in ("train","dev")}
    available=set(votes.values())-reserved-taken
    train=random.Random(SEEDS[0]).sample(sorted(k for k in available if split(k)=="train"),4000)
    dev=sorted(k for k in available if split(k)=="dev")
    assert len(dev)==3310
    pool=train+dev
    targets={v:i for i,v in enumerate(pool)}
    selected={b:k for b,k in votes.items() if k in targets}
    texts={}
    files=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    for file in files:
        meta=DEFAULT/".cache/huggingface/download/data"/(file.name+".metadata")
        if meta.exists():assert meta.read_text().splitlines()[0]==REVISION
        for batch in pq.ParquetFile(file).iter_batches(batch_size=2048,columns=["id","full_conversation.list.element.user"]):
            for j,battle in enumerate(batch.column(0).to_pylist()):
                if battle not in selected:continue
                turns=batch.column(1)[j].as_py()
                assert len(turns)==1 and turns[0]["user"]["role"]=="user"
                text="\n".join(p["text"] for p in turns[0]["user"]["content"])
                key=selected.pop(battle)
                assert prompt_id(text)==key
                s=scrub(text)
                s=re.sub(r"(?i)(?:https?://|www\.)[^\s\"'<>]+",r"[link]",s)
                s=re.sub(r"(?i)\b(?:bearer|key|passphrase|secret|password|api_?key|token)\s*[:=]\s*['\"]?[\w+\-./=]{8,}",r"[masked]",s)
                texts.setdefault(key,s)
    assert len(texts)==7310 and not selected
    rng=random.Random(SEEDS[1])
    rng.shuffle(pool)
    # Place extremely long texts together in separately audited groups.
    order=sorted(pool,key=lambda k:len(texts[k]),reverse=True)
    blocks=[[] for i in range(73)]
    for j,k in enumerate(order[:7300]):
        if j%73==0:
            h=list(range(73));rng.shuffle(h)
        blocks[h[j%73]].append(k)
    blocks.append(order[7300:])
    manifest={};counts=[]
    idx=[]
    def save(p,rows):
        if p.exists():assert records(p)==rows
        else:dump_lines(p,rows)
    for j,block in enumerate(blocks):
        rng.shuffle(block)
        qs=[]
        for i,k in enumerate(block):
            pid=f"X{j+1:02}{i+1:03}"
            idx.append(dict(id=pid,key=k,rank=targets[k]+1001 if targets[k]<4000 else None,part=split(k)))
            qs.append(dict(id=pid,prompt=texts[k]))
        f=OUT/f"batch_{j+1:02}.jsonl"
        save(f,qs)
        manifest[f.name]=sha(f)
        counts.append([j+1,len(qs),sum(len(x["prompt"]) for x in qs),max(len(x["prompt"]) for x in qs)])
    save(OUT/"index.jsonl",idx)
    manifest["index.jsonl"]=sha(OUT/"index.jsonl")
    freeze=dict(seeds=SEEDS,files=manifest,prev_lock=sha(PRIOR/"lock.json"),revision=REVISION)
    f=OUT/"lock.json"
    if f.exists():assert json.loads(f.read_text())==freeze
    else:dump_json(f,freeze)
    print(len(pool),sum(len(s) for s in texts.values()),sorted(counts,key=lambda r:-r[2])[:10],flush=True)
if __name__=="__main__":main()
