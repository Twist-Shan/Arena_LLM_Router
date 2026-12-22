"""Rebuild and pin a training-only extension from the public local Arena release."""
import sys,re,json,hashlib,random
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from prepare import DEFAULT,REVISION,prompt_id,split
from panel5000.prepare import scrub,read,lines,sha,freeze
import pyarrow.parquet as pq
BASELOCAL=BASE/"local"
OUT=BASELOCAL/"panel_all"
OLD=BASELOCAL/"panel5000"

def source():
    mapping={}
    for d in ["coverage_pilot","coverage_full"]:
        f=BASELOCAL/d
        assert sha(f/"index.jsonl")==read(f/"lock.json")["files"]["index.jsonl"]
        mapping.update({t["id"]:t["key"] for t in lines(f/"index.jsonl") if t["part"]=="train"})
    assert len(mapping)==len(set(mapping.values()))==5000
    with (BASELOCAL/"private"/"votes.jsonl").open(encoding="utf8") as f:
        votes={v["battle"]:v["id"] for v in map(json.loads,f) if v["split"]=="train"}
    pool=set(votes.values())
    assert len(votes)==31456 and len(pool)==29951 and all(split(k)=="train" for k in pool)
    reserved={v["id"] for tag in ("calibration","audit") for v in lines(BASELOCAL/(tag+".jsonl"))}
    old=set(mapping.values())
    assert len(reserved)==120 and not old&reserved and (reserved|old)<=pool
    seed=read(HERE/"plan.json")["extension_seed"]
    rng=random.Random(seed)
    a=sorted(pool-old-reserved);b=sorted(reserved)
    rng.shuffle(a);rng.shuffle(b)
    ext=a+b
    assert len(ext)==24951
    new={k:"A%05d"%(i+5001) for i,k in enumerate(ext)}
    wanted={bid:k for bid,k in votes.items() if k in new}
    return mapping,ext,new,wanted

def sanitize(text):
    # Sanitize before writing anything to the new local blind panel. Do not emit matched content.
    s=re.sub(r'''(?i)(?:[a-z]:)?[/\\](?:users|home)[/\\][^/\\\s]+''',"[home]",text)
    s=re.sub(r'''(?i)\b(?:bearer|key|passphrase|secret|password|api_?key|token)\s*[:=]\s*['"]?[\w+\-./=]{8,}''',"[masked]",s)
    s=re.sub(r'''(?i)\b(?:user[_-]?name|email|contact|social security number|ssn|employee id|student id|passport number|credit card number)\s*[:=]\s*['"]?[^\s;,'"]{3,}''',"[identifier]",s)
    s=re.sub(r'''(?i)(?:\b(?:sk|pk)_(?:live|test)_[a-z\d_-]+|(?:ssh-rsa|ssh-ed25519)\s+\S+)''',"[credential]",s)
    s=re.sub(r"(?i)\b(?:[\w.+-]{1,100})@[\w.-]+\.[a-z]{2,}", "[email]",s)
    s=re.sub(r"(?<!\d)\+\d(?:[() .-]*\d){8,14}(?!\d)","[phone]",s)
    s=re.sub(r"(?i)(?:https?://|www\.)[^\s<>]+","[link]",s)
    if not s.strip():s="[masked]"
    return scrub(s)

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    cfg=read(HERE/"plan.json")
    assert sha(OLD/"panel.npz")==read(OLD/"audit.json")["panel"]==cfg["previous_sha"]
    oldman=read(OLD/"manifest.json")
    assert sha(OLD/"blind.json")==oldman["blind_sha"]
    orig=read(OLD/"blind.json")
    old,ext,new,wanted=source()
    assert set(orig["ids"])==set(old)
    ids=orig["ids"]+[new[k] for k in ext]
    assert len(set(ids))==len(ids)==cfg["total"]
    keys=[old[i] for i in orig["ids"]]+ext
    assert len(set(keys))==29951
    ix=OUT/"index.jsonl"
    data="".join(json.dumps({"id":l,"key":k,"rank":j,"part":"train"})+"\n" for j,(l,k) in enumerate(zip(ids,keys),1)).encode()
    if ix.exists():assert ix.read_bytes()==data
    else:ix.write_bytes(data)
    print("Previous",len(old),"new",len(new),"index locked",flush=True)
    files=sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    texts={};counts=Counter();changed=0
    for f in files:
        info=DEFAULT/".cache/huggingface/download/data"/(f.name+".metadata")
        if info.exists():assert info.read_text().splitlines()[0]==REVISION
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2048,columns=["id","full_conversation.list.element.user"]):
            for i,battle in enumerate(batch.column(0).to_pylist()):
                if battle not in wanted:continue
                key=wanted.pop(battle)
                if new[key] in texts:continue
                v=batch.column(1)[i].as_py()
                assert len(v)==1 and v[0]["user"]["role"]=="user"
                text="\n".join(p["text"] for p in v[0]["user"]["content"])
                assert prompt_id(text)==key
                s,c=sanitize(text)
                counts.update(c);changed+=int(s!=text)
                texts[new[key]]=s
        print(f.name,len(texts),flush=True)
    assert not wanted and set(texts)==set(ids[5000:])
    assert not set(texts).intersection(orig["ids"])
    body=dict(ids=ids,prompts=texts,system=orig["system"])
    freeze(OUT/"blind.json",body)
    meta=dict(models=oldman["models"],plan_sha=sha(HERE/"plan.json"),index_sha=sha(ix),blind_sha=sha(OUT/"blind.json"),
        prior_sha=cfg["previous_sha"],revision=REVISION,masked_count=changed,masked_patterns=dict(counts),count=len(keys),
        chars=sum(map(len,texts.values())),max_chars=max(map(len,texts.values())),max_bytes=max(len(t.encode()) for t in texts.values()),
        new=len(texts),reserved_in_last_block=120)
    freeze(OUT/"manifest.json",meta)
    print({k:v for k,v in meta.items() if k in ("masked_count","count","chars","max_chars","max_bytes","new")})
if __name__=="__main__":run()
