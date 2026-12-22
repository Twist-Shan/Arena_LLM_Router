"""Independent single-turn OpenRouter rating jobs. Interactive secret entry. Append-only checkpoint."""
import sys,ssl,time,asyncio,random,json,re,hashlib,argparse
from collections import Counter
from pathlib import Path
import aiohttp
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from access import credential,ORIGIN
from prepare8 import OUT,read,sha

P=read(HERE/"plan.json")
MAN=read(OUT/"blind_manifest.json")
assert sha(OUT/"blind.json")==MAN["payload_sha256"] and sha(HERE/"plan.json")==MAN["plan_sha256"]
B=read(OUT/"blind.json")
MODELS={v["short"]:v for v in P["models"]}
# The endpoint explicitly rejected disabled reasoning in the preflight (HTTP 400).
MODELS["GLM"]={**MODELS["GLM"],"effort":"low"}
AX=P["axes"]
SCHEMA={"type":"object","properties":{k:{"type":"string","enum":list("01234?")} for k in AX},"additionalProperties":False,"required":list(AX)}
LEDGER=OUT/"calls.jsonl"
FORMAT={"type":"json_schema","json_schema":{"name":"necessity","strict":True,"schema":SCHEMA}}
def rating(data):
    if not isinstance(data,str):return None
    try:
        obj=json.loads(data)
        if sorted(obj)!=sorted(AX):return None
        if not all(str(obj[k]) in list("01234?") and type(obj[k]) in (str,int) for k in AX):return None
        return "".join(str(obj[k]) for k in AX)
    except (ValueError,TypeError,KeyError):return None
def load():
    if not LEDGER.exists():return []
    with LEDGER.open(encoding="utf8") as f:return [json.loads(v) for v in f if v.strip()]
def identifier(rec):return rec["m"],rec["r"],rec["i"]
def index(records):
    got={identifier(d):d for d in records if d.get("v")}
    assert len(got)==sum(bool(x.get("v")) for x in records)
    return got
def payload(job,m,limit):
    name,roundnum,i=job
    tag=hashlib.sha256(("judge-%d-%s-%d-%d"%(P["order_seed"],name,roundnum,i)).encode()).hexdigest()[:12]
    text=B["prompts"][B["ids"][i]]
    user=json.dumps(dict(sample=tag,prompt=text),ensure_ascii=False)
    req={"model":m["id"],"messages":[{"role":"system","content":B["system"]},{"role":"user","content":user}],
          "provider":{"only":[m["provider"]],"allow_fallbacks":False,"require_parameters":True,
                      "data_collection":"deny","zdr":True},
          "response_format":FORMAT,"max_tokens":limit,"stream":False}
    # Only the fixed rubric is eligible for explicit prefix caching. No response cache.
    if name=="Sonnet":
        req["messages"][0]["content"]=[{"type":"text","text":B["system"],"cache_control":{"type":"ephemeral"}}]
    if m["temp"]:req["temperature"]=P["temperature"]
    if m["effort"]=="off":req["reasoning"]={"enabled":False,"exclude":True}
    elif m["effort"]:req["reasoning"]={"effort":m["effort"],"exclude":True}
    return req
def brief_error(err):
    # Only classify errors, never echo response bodies or submitted data.
    msg=str(err).lower()
    return ",".join(t for t in ["no endpoints","provider","unavailable","route","guardrail","privacy","rate limit","zdr","retention","credits","sufficient","reasoning","temperature","output","max_tokens","structured","schema","invalid","forbidden","timeout","capacity","context","moderation","policy","safety","not support","required","not found","unauthorized","access","terminated","quota"] if t in msg)[:140]
def clean(s):return re.sub(r"[^a-zA-Z0-9_.:/ -]","",str(s))[:90]
async def ask(session,job,m,limit):
    req=payload(job,m,limit)
    start=time.time()
    rec=dict(m=job[0],r=job[1],i=job[2],tag=m["provider"],model=m["id"],version=sha(HERE/"judge.py")[:12],effort=m["effort"],limit=limit,ts=round(start,3),cost=0.,v=None)
    try:
        async with session.post(ORIGIN+"chat/completions",json=req,allow_redirects=False) as resp:
            rec["http"]=resp.status
            data=await resp.json(content_type=None)
            if not isinstance(data,dict):raise ValueError
            usage=data.get("usage") or {}
            rec.update(actual=clean(data.get("model","")),provider=clean(data.get("provider","")),
                       receipt=hashlib.sha256(str(data.get("id","")).encode()).hexdigest()[:20] if data.get("id") else "",
                       tin=int(usage.get("prompt_tokens") or 0),tout=int(usage.get("completion_tokens") or 0),
                       cached=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                       written=int((usage.get("prompt_tokens_details") or {}).get("cache_write_tokens") or 0),
                       thought=int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0))
            rec["cost"]=float(usage["cost"]) if usage.get("cost") is not None else (m["input"]*rec["tin"]+m["output"]*rec["tout"])*1e-6
            rec["bill"]=usage.get("cost") is not None
            if "error" in data or resp.status!=200:
                err=data.get("error") or {}
                rec.update(err=brief_error(err),ecode=clean(err.get("code","")) if isinstance(err,dict) else "")
            else:
                choice=data["choices"][0]
                msg=choice.get("message") or {}
                rec.update(finish=clean(choice.get("finish_reason","")),v=rating(msg.get("content")))
                if rec["v"] is None:rec["err"]="refusal" if msg.get("refusal") else "format_or_empty"
                if rec["actual"] and not (rec["actual"]==m["id"] or rec["actual"].startswith(m["id"]+"-")):
                    rec.update(err="model_mismatch",v=None)
    except Exception as e:
        rec.update(err=type(e).__name__,reason=type(getattr(e,"__cause__",None)).__name__)
    rec["sec"]=round(time.time()-start,2)
    return rec
def progress(recs):
    got=index(recs)
    return dict(ok=dict(Counter(d["m"] for d in got.values())),calls=len(recs),cost=round(sum(d["cost"] for d in recs),6),
                failed=len(recs)-len(got))
async def session_run(args):
    recs=load()
    got=index(recs)
    # Keep the same cap across repeats for a given prompt (including early pilot caps).
    # Some providers adapt their thinking budget to the requested output cap.
    caps={(d["m"],d["i"]):d["limit"] for d in recs if d.get("v") and d["r"]==1}
    filtered={identifier(d) for d in recs if d.get("finish")=="content_filter"}
    selected=args.models.split(",") if args.models else list(MODELS)
    assert set(selected)<=set(MODELS) and len(selected)==len(set(selected))
    if args.status:
        print(json.dumps(progress(recs)));return
    key=credential()
    pilot=[B["ids"].index(k) for k in MAN["pilot"]]
    todo={}
    for n in selected:
        jobs=[]
        for r in range(1,args.rounds+1):
            order=pilot[:args.pilot] if args.pilot else random.Random(P["order_seed"]+r).sample(range(200),200)
            jobs.extend((n,r,i) for i in order if (n,r,i) not in got and (n,r,i) not in filtered)
            if args.pilot:break
        todo[n]=jobs
    print("Target open requests", {k:len(v) for k,v in todo.items()},flush=True)
    sslctx=ssl.create_default_context()
    width={n:min(len(x),args.slow_parallel if n in ("Luna","Hydrogen","Kimi") and args.slow_parallel else args.parallel) for n,x in todo.items()}
    conn=aiohttp.TCPConnector(limit=sum(width.values()),ssl=sslctx,ttl_dns_cache=300)
    stamp=time.monotonic()
    spent=sum(d["cost"] for d in recs)
    reserved=0.
    halt=asyncio.Event()
    async with aiohttp.ClientSession(connector=conn,headers={"Authorization":"Bearer "+key},
            timeout=aiohttp.ClientTimeout(total=135,connect=25),trust_env=False) as session:
        with LEDGER.open("a",encoding="utf8",newline="\n") as file:
            async def group(n):
                nonlocal spent,reserved
                m=MODELS[n]
                jobs=iter(todo[n])
                errors=0
                stop=False
                async def worker():
                    nonlocal errors,stop,spent,reserved
                    while not halt.is_set() and not stop:
                        job=next(jobs,None)
                        if job is None:return
                        limit=args.limit or caps.get((n,job[2])) or {"Hydrogen":2048,"Luna":2048,"GLM":1536,"Kimi":384,"Sonnet":1024}.get(n,384)
                        for rep in range(args.retries+1):
                            if stop or halt.is_set():return
                            high=((len(B["prompts"][B["ids"][job[2]]].encode())+9000)*m["input"]*1.25+limit*m["output"])*1e-6
                            if spent+reserved+high>args.cap:
                                print("Cost boundary",round(spent,6),flush=True);halt.set();return
                            reserved+=high
                            row=await ask(session,job,m,limit)
                            reserved-=high
                            spent+=row["cost"]
                            file.write(json.dumps(row,separators=(",",":"))+"\n");file.flush()
                            recs.append(row)
                            if row["v"]:
                                errors=0
                                assert job not in got
                                got[job]=row
                            else:
                                errors+=1
                                if errors<=3:
                                    print(n,row.get("http"),row.get("err"),row.get("finish"),row.get("ecode"),flush=True)
                                if errors>=max(3,args.parallel) or row.get("http") in (400,401,402,403,404,422) or row.get("err")=="model_mismatch":stop=True
                            if len(recs)%100==0:print(len(got),"ok",round(spent,4),"USD",round(time.monotonic()-stamp),"s",flush=True)
                            if row["v"] or row.get("finish") in ("content_filter","length") or row.get("err")=="refusal" or stop:break
                            if rep<args.retries:await asyncio.sleep(4*(2**rep))
                await asyncio.gather(*(worker() for _ in range(width[n])))
            await asyncio.gather(*(group(k) for k in selected))
    print(json.dumps(progress(recs)),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--pilot",type=int,choices=range(1,11))
    parser.add_argument("--models")
    parser.add_argument("--cap",type=float,required=False,default=0.4)
    parser.add_argument("--rounds",type=int,choices=range(1,6),default=5)
    parser.add_argument("--parallel",type=int,choices=range(1,13),default=2)
    parser.add_argument("--slow-parallel",type=int,choices=range(1,33))
    parser.add_argument("--retries",type=int,choices=range(4),default=0)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    assert 0<args.cap<=15.
    asyncio.run(session_run(args))
