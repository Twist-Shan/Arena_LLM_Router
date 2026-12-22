"""Render a self-contained, offline rubric and exploratory correlation viewer."""
import json
import sys
from analyze import OUT,HERE,load,sha,AXES

sys.path.insert(0,str(HERE.parent/"dimension_selection"))
from report_open import mask_local


def build():
    rubric,q,_,_,hashes=load()
    data=json.loads((OUT/"summary.json").read_text(encoding="utf8"))
    assert data["hashes"]==hashes and data["axes"]==AXES
    data["rubric"]=rubric
    data["probes"]=json.loads((OUT/"probe_report.json").read_text(encoding="utf8"))["entries"]
    for case in data["cases"]:
        case["prompt"]=mask_local(q[case["id"]])
    tpl=(HERE/"viewer.html").read_text(encoding="utf8")
    assert tpl.count("__ANALYSIS__")==1
    obj=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    safe=obj.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    (OUT/"index.html").write_text(tpl.replace("__ANALYSIS__",safe),encoding="utf8")
    print("Offline viewer ready",sha(OUT/"index.html")[:12])


if __name__=="__main__":
    build()
