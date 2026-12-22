"""Single new rating per missing judge x new training ID. No dev text, outcomes or prior answers."""
import argparse,asyncio,ssl,sys,json,time,re
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"local"/"panel_all"
sys.path.insert(0,str(HERE.parent/"panel8"))
import aiohttp
import judge as api
from access import credential, lookup
from prepare8 import read,sha
PLAN=read(HERE/"plan.json")
MAN=read(OUT/"manifest.json")
assert MAN["index_sha"]==sha(OUT/"index.jsonl") and MAN["prior_sha"]==PLAN["previous_sha"]
assert MAN["blind_sha"]==sha(OUT/"blind.json") and MAN["plan_sha"]==sha(HERE/"plan.json")
api.B=read(OUT/"blind.json")
api.P={**PLAN,"models":MAN["models"]}
cfg={m["short"]:m for m in MAN["models"]}
assert list(cfg)==["DS","Qwen4","GLM"] and all(m==api.MODELS[n] for n,m in cfg.items())
assert api.AX==PLAN["axes"] and len(api.B["ids"])==29951
assert set(api.B["prompts"])==set(api.B["ids"][5000:])
LEDGER=OUT/"calls.jsonl"
def records():
    if not LEDGER.exists():return []
    data=LEDGER.read_bytes()
    if data and not data.endswith(b"\n"):raise ValueError("Incomplete ledger tail")
    return [json.loads(d) for d in data.split(b"\n") if d]
def blocked(row):return row.get("finish")=="content_filter" or row.get("err")=="refusal" or row.get("http")==403
def bill(key,prior):
    info=lookup(key,"key")
    if "usage" not in info:return
    amt=info["usage"]
    if amt is None:return
    start=OUT/"usage_before.json"
    if not start.exists() and not LEDGER.exists():
        start.write_text(json.dumps({"usage":amt}),encoding="utf8")
    if start.exists():
        dx=amt-read(start)["usage"]
        if -0.001<=dx<=5.1:
            print("Key spend change",round(dx,7),"USD. Recorded",round(prior,7),"USD",flush=True)
            (OUT/"billing.json").write_text(json.dumps(dict(usage_change=dx,receipts=prior)),encoding="utf8")
async def run(args):
    rows=records()
    got=api.index(rows)
    done=set(got)|{api.identifier(r) for r in rows if blocked(r)}
    tasks={m:[(m,1,i) for i in range(5000,args.end) if (m,1,i) not in done] for m in cfg}
    limits=[(r["m"],r["i"]) for r in rows if r.get("finish")=="length"]
    spent=sum(r["cost"] for r in rows)
    print("New training ratings pending", {k:len(v) for k,v in tasks.items()},flush=True)
    if not args.reconcile and not any(tasks.values()):return
    key=credential()
    bill(key,spent)
    if args.reconcile:return
    stop=asyncio.Event()
    reserved=0.
    start=time.monotonic()
    timeout=aiohttp.ClientTimeout(total=145,connect=25)
    widths={"DS":args.parallel,"Qwen4":args.parallel,"GLM":args.glm_parallel}
    conn=aiohttp.TCPConnector(limit=sum(widths.values()),ssl=ssl.create_default_context(),ttl_dns_cache=300)
    lockhash=sha(HERE/"score.py")[:12]
    async with aiohttp.ClientSession(headers={"Authorization":"Bearer "+key},connector=conn,timeout=timeout,trust_env=False) as s:
        with LEDGER.open("a",encoding="utf8",newline="\n") as f:
            async def group(m,jobs,width):
                fail=0
                halt=False
                cursor=iter(jobs)
                model=cfg[m]
                async def worker():
                    nonlocal spent,reserved,halt,fail
                    while not halt and not stop.is_set():
                        task=next(cursor,None)
                        if task is None:return
                        i=task[2]
                        assert task not in done and 5000<=i<29951
                        lim=1536 if m=="GLM" else 384
                        if (m,i) in limits:lim*=2
                        for rep in range(6):
                            if stop.is_set() or halt:return
                            size=len(api.B["prompts"][api.B["ids"][i]].encode("utf8"))
                            bound=((size+12000)*model["input"]*1.25+lim*model["output"])*1.e-6
                            if spent+reserved+bound>args.cap:
                                print("Guard reached",spent,flush=True);stop.set();return
                            reserved+=bound
                            rec=await api.ask(s,task,model,lim)
                            reserved-=bound
                            rec["runner"]=lockhash
                            spent+=rec["cost"]
                            rows.append(rec)
                            f.write(json.dumps(rec,separators=(",",":"))+"\n")
                            f.flush()
                            if rec["v"]:
                                assert task not in done
                                done.add(task);got[task]=rec;fail=0
                            else:
                                fail+=1
                                if fail<=2 and len(rows)<100:print(m,rec.get("http"),rec.get("err"),rec.get("finish"),flush=True)
                                if blocked(rec):done.add(task)
                                if (fail>=max(width*3,12) and rec.get("http")!=429) or rec.get("http") in (401,402,404) or rec.get("err")=="model_mismatch":
                                    halt=True;print("Paused",m,rec.get("http"),rec.get("err"),flush=True)
                            if len(rows)%1000==0:
                                print(len(got),"valid",len(rows),"calls",round(spent,5),"USD",round(time.monotonic()-start),"s",flush=True)
                            if task in done or halt:break
                            if rec.get("finish")=="length" and lim<3072:
                                lim*=2
                            elif rec.get("http") in (400,422):break
                            if rep<5:await asyncio.sleep(min(60., (1.5 if rec.get("http")!=429 else 5.)*2**rep)+(i%19)/10.)
                await asyncio.gather(*(worker() for _ in range(min(width,len(jobs)))))
            # Validate the first 10 new items for each route. Keep every valid receipt.
            if not rows:
                await asyncio.gather(*(group(m,j[:10],4) for m,j in tasks.items()))
                print("Check",api.progress(rows),flush=True)
                if spent>.01 or any(sum(t in got for t in j[:10])<min(8,len(j[:10])) for j in tasks.values()):
                    print("Check incomplete");return
                tasks={m:[t for t in j if t not in done] for m,j in tasks.items()}
            await asyncio.gather(*(group(m,j,widths[m]) for m,j in tasks.items()))
    print(api.progress(rows),flush=True)
    bill(key,spent)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--end",type=int,default=29951)
    cli.add_argument("--parallel",type=int,default=40,choices=range(1,65))
    cli.add_argument("--glm-parallel",type=int,default=84,choices=range(1,101))
    cli.add_argument("--cap",type=float,default=5.00)
    cli.add_argument("--status",action="store_true")
    cli.add_argument("--reconcile",action="store_true")
    args=cli.parse_args()
    assert 5000<args.end<=29951 and 0<args.cap<=5.00
    if args.status:
        print(api.progress(records()))
    else:
        asyncio.run(run(args))
