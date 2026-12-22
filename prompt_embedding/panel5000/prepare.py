"""Select only scrubbed public Arena first-turn text for the 4,800 new training IDs."""
from pathlib import Path
from collections import Counter
import hashlib,json,random,re
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE/"local"
OUT=ROOT/"panel5000"
OLD=ROOT/"panel8"
def read(path):return json.loads(path.read_text(encoding="utf8"))
def lines(path):return [json.loads(l) for l in path.read_text(encoding="utf8").split("\n") if l.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def freeze(path,v):
    s=(json.dumps(v,sort_keys=True,ensure_ascii=False,indent=2)+"\n").encode("utf8")
    if path.exists():assert path.read_bytes()==s, path.name
    else:path.write_bytes(s)
def collect():
    first,second=ROOT/"coverage_pilot",ROOT/"coverage_full"
    assert sha(first/"lock.json")==read(second/"lock.json")["prev_lock"]
    train={};dev=set();prompts={}
    for folder in first,second:
        f=read(folder/"lock.json")["files"]
        assert all(sha(folder/k)==v for k,v in f.items())
        for d in lines(folder/"index.jsonl"):
            if d["part"]=="train":train[d["id"]]=d["key"]
            else:dev.add(d["key"])
        for k in f:
            if k!="index.jsonl":
                for d in lines(folder/k):
                    if d["id"] in train:prompts[d["id"]]=d["prompt"]
    assert len(train)==len(set(train.values()))==len(prompts)==5000 and len(dev)==3610
    assert not set(train.values()).intersection(dev)
    return prompts

# No network calls, no raw matches printed. The first scrub took place in coverage_pilot / coverage_full.
PATTERNS=[
("private-material", r"-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?-----END [^-]*PRIVATE KEY-----"),
("link",r'''(?:https?://|ftp://|www\.)[^\s"'<>]*'''),
("email",r"[\w.+-]+@[\w.-]+\.[a-z]{2,}"),
("home",r"(?:[a-z]:)?[/\\](?:users|home)[/\\][^/\\\s]+"),
("credential",r'''(?:authorization|auth[_ -]?token|api[_ -]?key|access[_ -]?key|access[_ -]?token|cookie|private[_ -]?key|passphrase|password|passwd|secret|token|client[_ -]?secret|密钥|密码)\s*['"]?\s*[:=：]\s*['"]?(?:bearer\s+)?[^\s'";,}\]]{3,}'''),
("credential",r"(?:bearer\s+[\w./=+-]{6,}|sk-[\w-]{9,}|gh[pousr]_[a-z\d]{12,}|AKIA[A-Z\d]{16}|AIza[0-9A-Za-z_-]{30,}|[a-z\d_-]{20,}\.[\w-]{20,}\.[\w-]{15,})"),
("domain",r"(?<![\w@])(?:[a-z\d][a-z\d-]*\.)+(?:com|cn|io|org|net|edu|ai|uk|us|dev|me|xyz|co|fr|br|de|es|info|app|it|jp|ru|in|gov|biz|eu|au|ca|kr|tw|hk|id|pl|br|tv|cc|link|ch|cloud)\b(?:/[^\s<>]*)?"),
("ip",r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
("handle",r"(?<!\w)@[\w.-]{2,}"),
("account",r"(?<!\d)(?:\+\d{1,3}[ -]?)?(?:\(?\d{2,4}\)?[ -.]){2,4}\d{3,5}(?!\d)|\d{8,}"),
("identifier",r"(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[a-z0-9+/=_-]{32,})"),
("name",r"(?-i:(?:[Mm]y (?:full )?name is|[Dd]ear|[Rr]egards,|[Ss]incerely,|[Ss]igned,|[Ff]ull [Nn]ame\s*:|[Ff]irst [Nn]ame\s*:|[Ll]ast [Nn]ame\s*:|[Cc]ontact [Nn]ame\s*:)\s+(?:[A-Z][a-zA-Z'’-]{1,25}(?:[ \t]+|(?=[,.:!?\r\n]|$))){1,4})"),
("name",r"(?:我叫|我的名字是|姓名[：:])[ \t]*[\u4e00-\u9fff]{2,5}"),
("address",r"\b\d{1,6}\s+(?:[A-Z][\w.-]*\s+){1,4}(?:street|st\.|avenue|ave\.|road|rd\.|drive|boulevard|lane|blvd\.|court)\b"),
("profile",r"(?:date of birth|home address|mailing address|full address|phone number|contact details|permanent address|生日|身份证号|电话|住址)\s*[:：][^\r\n;]{2,95}")]
def scrub(s):
    changed=Counter()
    for kind,pat in PATTERNS:
        s,n=re.subn(pat,"["+kind+"]",s,flags=re.I)
        if n:changed[kind]+=n
    assert not re.search(r"(?i)https?://|www\.|sk-[\w-]{15,}|gh[pousr]_[a-z\d]{15,}|AKIA[A-Z\d]{16}|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\d{9,}",s)
    assert s.strip()
    return s,changed
def main():
    p=read(HERE/"plan.json"); old=read(OLD/"blind_manifest.json")
    assert sha(OLD/"blind.json")==old["payload_sha256"] and sha(OLD/"panel.npz")==p["previous_sha"]
    assert sha(BASE/"panel8"/"plan.json")==old["plan_sha256"]
    source=read(OLD/"blind.json")
    ext=collect()
    prefix=source["ids"]
    assert len(prefix)==200 and set(prefix)<=set(ext)
    order=prefix+random.Random(p["extension_seed"]).sample(sorted(set(ext)-set(prefix)),4800)
    prompts={}; counts=Counter(); changed=[]
    for label in order[200:]:
        text,c=scrub(ext[label])
        prompts[label]=text
        if c:counts.update(c);changed.append(label)
    assert len(prompts)==4800 and not set(prompts)&set(prefix)
    cfg=[dict(m) for m in read(BASE/"panel8"/"plan.json")["models"][:3]]
    assert [m["short"] for m in cfg]==p["judges"]
    cfg[2]["effort"]="low"
    payload=dict(prompts=prompts,system=source["system"],ids=order)
    OUT.mkdir(exist_ok=True,parents=True)
    freeze(OUT/"blind.json",payload)
    meta=dict(models=cfg,plan_sha=sha(HERE/"plan.json"),blind_sha=sha(OUT/"blind.json"),
              coverage_sha=sha(ROOT/"coverage_full"/"lock.json"),prior_sha=p["previous_sha"],
              masked_count=len(changed),masked_patterns=dict(counts),chars=sum(map(len,prompts.values())),
              max_chars=max(map(len,prompts.values())),count=len(order),new=len(prompts))
    freeze(OUT/"manifest.json",meta)
    print({k:v for k,v in meta.items() if k not in ("models","blind_sha","plan_sha","coverage_sha","prior_sha")})
if __name__=="__main__":main()
