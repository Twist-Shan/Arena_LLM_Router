"""Inspect a live scoring ledger without loading the prompt text or an API credential."""
from collections import Counter
from pathlib import Path
import json, time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"local"/"panel8"
LEDGER=OUT/"calls.jsonl"
PLAN=json.loads((ROOT/"panel8"/"plan.json").read_text(encoding="utf8"))
NAMES=[x["short"] for x in PLAN["models"]]

def ledger():
    raw=LEDGER.read_bytes() if LEDGER.is_file() else b""
    # A concurrent response still being written is not part of this snapshot.
    return [json.loads(line) for line in raw.split(b"\n")[:-1] if line]

def key(d):
    return d["m"],d["r"],d["i"]

def status(rows):
    now=time.time()
    n=0
    est=0
    print("model     ok  by round                 err    USD    est1k  cached%   last60s")
    for m in NAMES:
        subset=[d for d in rows if d["m"]==m]
        done=[d for d in subset if d.get("v")]
        n+=len(done)
        runs=Counter(d["r"] for d in done)
        spend=sum(d["cost"] for d in subset)
        last=[d for d in subset if "written" in d and d.get("v")][-100:]
        latest=sum(d["cost"] for d in last)/len(last) if last else spend/max(1,len(done))
        forecast=spend+latest*(1000-len(done))
        est+=forecast
        share=sum(d["cached"] for d in last)/max(sum(d["tin"] for d in last),1)
        speed=sum(now-d["ts"]-d["sec"]<60 for d in done)
        print(f"{m:<9}{len(done):>4}  {' '.join(str(runs[r]).rjust(3) for r in range(1,6))}   {len(subset)-len(done):>4}   {spend:6.3f}   {forecast:6.3f}   {share:6.1%}     {speed}")
    print(f"{n} valid / {len(rows)} calls. USD {sum(d['cost'] for d in rows):.5f}. Forecast USD {est:.3f} (based on recent valid calls).")
    print(Counter((d['m'],d.get('http'),d.get('err'),d.get('finish')) for d in rows if not d.get('v')).most_common(16))

if __name__=="__main__":
    status(ledger())
