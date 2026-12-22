"""Recover exhausted prefix jobs separately. Merge only after score.py has exited."""
import sys,asyncio,json,time,ssl
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import assemble as a
import score as b

PATH=a.OUT/"recovery.jsonl"
def staged():
    if not PATH.is_file():return []
    data=PATH.read_bytes()
    assert data.endswith(b"\n")
    return [json.loads(d) for d in data.split(b"\n") if d]

def combined():
    rows=a.records()
    added=staged()
    known={(r["m"],r["i"],r["ts"]) for r in rows}
    delta=[r for r in added if (r["m"],r["i"],r["ts"]) not in known]
    return rows+delta,delta

def prepare():
    rows,_=combined()
    prefix=[r for r in rows if r["i"]<20000]
    per=defaultdict(list)
    for r in prefix:
        per[b.api.identifier(r)].append(r)
    assert len(per)==45000
    missing=[]
    for job,attempts in per.items():
        if any(r.get("v") or b.blocked(r) for r in attempts):continue
        # A primary worker expires after six completed failures. Never compete for any other job.
        assert len(attempts)>=6 and time.time()>attempts[-1]["ts"]+attempts[-1]["sec"]+5
        assert all(r["http"]==429 or r.get("finish")=="length" or
                   (r.get("http") in (400,404,422) and "budget" in r) for r in attempts)
        missing.append(job)
    assert set(missing)<={("Qwen4",1,i) for i in (15848,15898,16177)}|{("GLM",1,19435)}
    assert sum(r["cost"] for r in rows)<4.98
    return missing

async def recover(budget):
    jobs=prepare()
    print("Exhausted prefix jobs",len(jobs),flush=True)
    if not jobs:return
    if budget is not None:
        assert jobs==[("GLM",1,19435)] and budget in (0,512)
        original_payload=b.api.payload
        def limited_payload(job,m,limit):
            request=original_payload(job,m,limit)
            request["reasoning"]=({"max_tokens":budget,"exclude":True} if budget
                                  else {"enabled":False,"exclude":True})
            return request
        b.api.payload=limited_payload
    key=b.credential()
    timeout=b.aiohttp.ClientTimeout(total=260,connect=25)
    conn=b.aiohttp.TCPConnector(limit=2,ssl=ssl.create_default_context())
    stamp=a.sha(Path(__file__))[:12]
    async with b.aiohttp.ClientSession(headers={"Authorization":"Bearer "+key},connector=conn,timeout=timeout,trust_env=False) as s:
        with PATH.open("a",encoding="utf8",newline="\n") as f:
            async def retry(job):
                m=b.cfg[job[0]]
                lengths=0
                for k in range(5):
                    limit=1536 if job[0]=="GLM" else 384
                    rec=await b.api.ask(s,job,m,limit)
                    rec["runner"]=stamp
                    if budget is not None:
                        rec.update(budget=budget,effort="capped" if budget else "off")
                    f.write(json.dumps(rec,separators=(",",":"))+"\n");f.flush()
                    print(job[0],rec.get("http"),rec.get("finish"),bool(rec["v"]),rec["cost"],flush=True)
                    if budget is None and rec.get("finish")=="length" and not rec["v"] and job[0]=="GLM":
                        lengths+=1
                        if lengths>=2:return
                        await asyncio.sleep(5)
                        continue
                    if rec.get("http")!=429:return
                    await asyncio.sleep(10*(2**k))
            await asyncio.gather(*(retry(job) for job in sorted(jobs)))

def freeze(merge):
    rows,extra=combined()
    if merge:
        assert len({(r["m"],r["i"]) for r in rows})==74853
        assert b.records()==rows[:len(rows)-len(extra)]
        original=a.records
        a.records=lambda:rows
        a.load() # verify the combined ledger before doing anything
        a.records=original
        if extra:
            with b.LEDGER.open("a",encoding="utf8",newline="\n") as f:
                for r in extra:f.write(json.dumps(r,separators=(",",":"))+"\n")
        assert b.records()==rows and not combined()[1]
        print("Recovery receipts appended",len(extra))
    else:
        a.records=lambda:[r for r in rows if r["i"]<20000]
        a.run()
        assert (a.OUT/"targets_20000.npz").exists()
if __name__=="__main__":
    command,=sys.argv[1:]
    if command in ("retry","limit","off"):
        asyncio.run(recover({"retry":None,"limit":512,"off":0}[command]))
    elif command in ("prefix","merge"):freeze(command=="merge")
    else:raise ValueError("retry, prefix, or merge")
