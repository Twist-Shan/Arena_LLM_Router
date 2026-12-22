"""Build an offline, prompt-only score viewer. Never include preferences, answers or model names."""
import sys,json
import numpy as np
from aggregate import inputs,OUT,HERE,ROOT,read,AXES
from packets import sample
sys.path.insert(0,str(ROOT/"logloss_pilot"))
from build_review import mask_local

def main():
    ids,_,n,m,d,_,hashes=inputs()
    assert read(OUT/"labels.json")["hashes"]==hashes
    q=sample()[0]
    def code(v):return ''.join('?' if np.isnan(x) else str(int(x)) for x in v)
    data=[dict(id=k,prompt=mask_local(q[i]["prompt"]),n=code(n[i]),d=code(d[i]),runs=[code(r) for r in m[:,i]]) for i,k in enumerate(ids)]
    direct=read(OUT/"direct.json")
    proxy=read(OUT/"proxy.json")
    metrics=[direct["main"],direct["only100"],proxy["solo"],proxy["augmented"]]
    dims=[s.split("　") for s in (HERE/"protocol.txt").read_text(encoding="utf8").splitlines() if len(s)>2 and s[0] in AXES and s[1]==" " and "　" in s]
    assert ''.join(k[0] for k,v in dims)==AXES and all(len(v.split("｜"))==4 for k,v in dims)
    payload=json.dumps(dict(rows=data,metrics=metrics,dims=dims),ensure_ascii=True,allow_nan=False)
    template=(HERE/"view.html").read_text(encoding="utf8")
    text=template.replace("__PAYLOAD__",payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026"))
    assert text.count("</script>")==1 and "__PAYLOAD__" not in text
    (OUT/"index.html").write_text(text,encoding="utf8")
if __name__=="__main__":main()
