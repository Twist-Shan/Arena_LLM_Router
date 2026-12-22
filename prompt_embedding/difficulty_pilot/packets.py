"""Generate shuffled question-only ballots and masks without preference data."""
from pathlib import Path
import json, random, hashlib, unicodedata
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/"local"
OUT=LOCAL/"difficulty_pilot"
OPEN=LOCAL/"open100"
AXES="KRMIFEGCVQ"
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return list(map(json.loads,p.read_text(encoding='utf8').splitlines()))
def mask(s):return ''.join('+' if a in '1234' else a for a in s)
def sample():
    lock=read(OPEN/"open_lock.json")
    for f in ("questions.jsonl","sample_index.jsonl"):
        assert sha(OPEN/f)==lock["files"][f]
    summary=read(LOCAL/"ten_dimensions/summary.json")
    assert summary["axes"]==AXES
    questions=lines(OPEN/"questions.jsonl")
    scores={v["id"]:v["score"] for v in summary["cases"]}
    keys={v["id"]:v["sha256"] for v in lines(OPEN/"sample_index.jsonl")}
    assert len(scores)==100 and list(scores)==[q["id"] for q in questions] and set(scores)==set(keys)
    assert all(hashlib.sha256(unicodedata.normalize("NFC",q["prompt"].replace("\r\n","\n")).strip().encode("utf8")).hexdigest()==keys[q["id"]] for q in questions)
    return questions,scores,keys

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    questions,scores,_=sample()
    for judge,seed in zip("abc",(4591,1229,7823)):
        order=questions.copy()
        random.Random(seed).shuffle(order)
        ballot=[dict(id=q["id"],mask=mask(scores[q["id"]]),prompt=q["prompt"]) for q in order]
        (OUT/f"blind_{judge}.jsonl").write_bytes("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in ballot).encode())
if __name__=="__main__":main()
