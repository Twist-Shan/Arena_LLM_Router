"""Random nested training sets, fixed development questions. No answer or outcome enters ballots."""
from pathlib import Path
import sys,json,hashlib,random,re
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"dimension_selection"))
from draw_open import DEFAULT,REVISION,prompt_id,split,records,masked,dump_json,dump_lines
import pyarrow.parquet as pq
OUT=ROOT/"local"/"coverage_pilot"
LOCAL=ROOT/"local"
SEEDS=[7613,3727,6199]
N=1000
D=300
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scrub(text):
    s=masked(text)
    s=re.sub(r"(?i)(?<!\w)(?:bearer\s+[\w\-\.+/=]{12,}|[a-z0-9_-]{30,}\.[\w-]{25,}\.[\w-]{20,})","[masked]",s)
    s=re.sub(r"(?i)((?:https?://|www\.)[^\s<>\"'?]+)\?[^\s<>\"']+",r"\1?[masked]",s)
    s=re.sub(r"(?i)/(?:users|home)/[^/\s]+","/[home]",s)
    return s
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    votes={}
    with (LOCAL/"private"/"votes.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["split"] in ("train","dev"):
                votes[row["battle"]]=row["id"]
    train={k for k in votes.values() if split(k)=="train"}
    dev={k for k in votes.values() if split(k)=="dev"}
    assert len(train)==29951 and len(dev)==3610
    reserved={r["id"] for s in ["calibration","audit"] for r in records(LOCAL/(s+".jsonl"))}
    old=[r["sha256"] for r in records(LOCAL/"open100"/"sample_index.jsonl")]
    assert len(old)==100 and set(old)<=train and len(reserved)==120 and not set(old)&reserved
    new=old+random.Random(SEEDS[0]).sample(sorted(train-set(old)-reserved),N-len(old))
    valid=random.Random(SEEDS[1]).sample(sorted(dev),D)
    pool=new+valid
    target={k:i for i,k in enumerate(pool)}
    assert len(target)==N+D
    selected={b:k for b,k in votes.items() if k in target}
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
                texts.setdefault(key,scrub(text))
    assert len(texts)==N+D and not selected
    # Balance annotation workload while keeping membership and split hidden.
    rng=random.Random(SEEDS[2])
    rng.shuffle(pool)
    blocks=[[] for _ in range((N+D)//100)]
    for i,k in enumerate(sorted(pool,key=lambda x:-len(texts[x]))):
        if i%len(blocks)==0:
            order=list(range(len(blocks)));rng.shuffle(order)
        blocks[order[i%len(blocks)]].append(k)
    idx=[]
    lock=OUT/"lock.json"
    def write(p,rows):
        if p.exists():
            assert records(p)==rows
        else:dump_lines(p,rows)
    manifest={}
    for j,block in enumerate(blocks):
        rng.shuffle(block)
        qs=[]
        for i,k in enumerate(block):
            pid=f"{chr(65+j)}{i+1:03}"
            idx.append(dict(id=pid,key=k,rank=target[k]+1 if target[k]<N else None,part=split(k)))
            qs.append(dict(id=pid,prompt=texts[k]))
        fp=OUT/f"blind_{chr(65+j)}.jsonl"
        write(fp,qs)
        manifest[fp.name]=sha(fp)
        print(fp.name,len(qs),sum(len(x["prompt"]) for x in qs),max(len(x["prompt"]) for x in qs))
    write(OUT/"index.jsonl",idx)
    manifest["index.jsonl"]=sha(OUT/"index.jsonl")
    frozen=dict(seeds=SEEDS,train=N,dev=D,files=manifest,revision=REVISION,old_prefix=100)
    if lock.exists():assert json.loads(lock.read_text())==frozen
    else:dump_json(lock,frozen)
if __name__=="__main__":main()
