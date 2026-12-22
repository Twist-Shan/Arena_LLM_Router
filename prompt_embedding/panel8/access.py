"""Interactive OpenRouter key check. No key material, request header or response content is logged."""
import getpass
import json
import re
import ssl
import sys
import urllib.request
import urllib.error

ORIGIN="https://openrouter.ai/api/v1/"
def credential():
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal required for hidden key entry.")
    v=getpass.getpass("OPENROUTER_INPUT> ").strip()
    if not re.fullmatch(r"sk-or-v1-[a-fA-F0-9]{64}",v):
        raise RuntimeError("Unexpected credential format")
    return v

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def lookup(key,path):
    assert path in ("key","credits")
    req=urllib.request.Request(ORIGIN+path,headers={"Authorization":"Bearer "+key,"Accept":"application/json"})
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect)
    try:
        with client.open(req,timeout=25) as res:
            data=json.load(res)["data"]
        if path=="key":
            return {k:data.get(k) for k in ("limit_remaining","is_free_tier","limit_reset","is_provisioning_key","expires_at","usage_daily","usage")}
        return {"available_for_pilot":float(data["total_credits"])-float(data["total_usage"])>=0.5,
                "available_for_expected_run":float(data["total_credits"])-float(data["total_usage"])>=15.}
    except urllib.error.HTTPError as e:
        return {"status":int(e.code)}
    except Exception as e:
        return {"connection":type(e).__name__,"reason":type(getattr(e,"reason",None)).__name__}

if __name__=="__main__":
    key=credential()
    info=lookup(key,"key")
    if "--reconcile" in sys.argv:
        from pathlib import Path
        path=Path(__file__).resolve().parents[1]/"local"/"panel8"/"calls.jsonl"
        spend=sum(json.loads(line)["cost"] for line in path.read_text(encoding="utf8").splitlines())
        print("Recorded USD",round(spend,6))
        for name in ("usage_daily","usage"):
            used=info.get(name)
            if used is not None and -0.0001<=used-spend<=0.50:
                print("Within reconciliation range",name,round(used,6),"USD",round(used-spend,6),"additional USD")
            else:
                print(name,"outside run-specific range or unavailable")
        sys.exit(0)
    print(json.dumps(info))
    if "limit_remaining" in info:
        print(json.dumps(lookup(key,"credits")))
