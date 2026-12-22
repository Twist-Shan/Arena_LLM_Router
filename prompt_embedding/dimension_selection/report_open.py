"""Validate the entire pilot and make a local searchable audit view and summary tables."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from open_checks import (OUT, PERM, freeze, free_text, check_sample, codes,
                         read_tsv, fingerprint, lock, digest, dump_json)
from match_open import aligned

HERE=Path(__file__).resolve().parent
DIMS=dict(K="题面外知识",R="分析与推理",M="数学运算与形式推导",I="编程与实现",
          F="给定材料的理解与忠实处理",E="讲解与受众适配",G="创意与文风",C="额外输出约束")


def tab(path,rows):
    with (OUT/path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerows(rows)


def old_criteria(q):
    old={r:read_tsv(r+".tsv",3) for r in "DE"}
    for r,items in old.items():
        assert set(items)==set(q)
        for pid,(dims,missing) in items.items():
            assert dims in ("-","?") or (set(dims)<=DIMS.keys() and len(dims)==len(set(dims))), (r,pid,dims)
    out={}
    for dim in DIMS:
        a,b=[{p for p,(v,_) in old[s].items() if dim in v} for s in "DE"]
        out[dim]=dict(D=len(a),E=len(b),both=sorted(a&b),either=sorted(a|b))
    gap=[{p for p,(v,extra) in old[s].items() if extra!="-"} for s in "DE"]
    unknown=[{p for p,(v,extra) in old[s].items() if v=="?"} for s in "DE"]
    return old, dict(dims=out, gap_by_rater=[sorted(i) for i in gap],gap_both=sorted(gap[0]&gap[1]),
                     unknown=[sorted(i) for i in unknown])


def mask_local(text):
    text=re.sub(r"(?m)^[\w.-]+@[\w.-]+(?=\s)", "[local account]", text)
    text=re.sub(r"(?m)^\w+_\d{12,}\s*", "[local ID] ", text)
    text=re.sub(r"(?i)https?://[^\s\"'<>]+", "[link]", text)
    text=re.sub(r"(?i)(?:[a-z]:\\users\\|/(?:users|home)/)[^\s\\/]+","[local home]", text)
    return text


def build():
    q=check_sample()
    freeze()
    raw,groupings,sizes=free_text(q)
    alignment=aligned(q,groupings)
    dump_json(OUT/"alignment.json",alignment)
    tax=read_tsv("taxonomy.tsv",3)
    by_id={k:codes(v) for k,v in read_tsv("coded.tsv",2).items()}
    assert set(q)==set(by_id) and set(tax)=={k for v in by_id.values() for k in v}
    lock("codes_lock.json",fingerprint(["taxonomy.tsv","coded.tsv"]))
    mapping={}
    for line in (HERE/"open_to_eight.tsv").read_text(encoding="utf8").splitlines():
        key,rel,dim,note=line.split("\t")
        assert key not in mapping and (dim=="-" or set(dim)<=DIMS.keys())
        mapping[key]=dict(relation=rel,dims=dim,note=note)
    assert set(mapping)==set(tax)
    tagged,comp=old_criteria(q)
    lock("closed_lock.json",dict(files=fingerprint(["D.tsv","E.tsv"]),
                                guide=digest((HERE/"compare_guide.txt").read_text(encoding="utf8"))))
    groups={}
    rows=[["编号","能力","判定依据","总题数","主题数","原八维关系","相关维度","对照说明","题号"]]
    for k,(name,definition) in tax.items():
        ids=[p for p in q if k in by_id[p]]
        primary=[p for p in ids if by_id[p][0]==k]
        groups[k]=dict(name=name,definition=definition,ids=ids,primary=primary,**mapping[k])
        rows.append([k,name,definition,len(ids),len(primary),*mapping[k].values(),",".join(ids)])
    tab("groups.csv",rows)
    stats=dict(n=len(q),open=sizes,labels=sum(len(g["ids"]) for g in groups.values()),
               multiplicity=dict(Counter(map(len,by_id.values()))),
               mapping_counts=dict(Counter(g["relation"] for g in groups.values())),
               groups=groups,closed=comp)
    assert sum(len(g["primary"]) for g in groups.values())==len(q)
    dump_json(OUT/"results.json",stats)
    cases=[]
    rows=[["编号","主能力","其他能力","A自由短语","B自由短语","C自由短语","D原八维","D补充","E原八维","E补充"]]
    for key,prompt in q.items():
        free=[raw[c][key] for c in PERM]
        old=[tagged[r][key] for r in "DE"]
        cases.append(dict(id=key,text=mask_local(prompt),tags=by_id[key],free=free,old=old))
        names=[tax[k][0] for k in by_id[key]]
        rows.append([key,names[0],"、".join(names[1:]),*free,*old[0],*old[1]])
    assert not any(str(v).startswith(("=","+","@","-")) and v!="-" for row in rows for v in row)
    tab("cases.csv",rows)
    page=(HERE/"inspect_template.html").read_text(encoding="utf8")
    data=dict(cases=cases,groups=groups,dims=DIMS)
    payload=json.dumps(data,ensure_ascii=True).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    assert page.count("__OPEN_DATA__")==1
    (OUT/"inspect.html").write_text(page.replace("__OPEN_DATA__",payload),encoding="utf8")
    print(stats["n"],stats["labels"],stats["multiplicity"],stats["mapping_counts"])
    print([(k,m["D"],m["E"],len(m["both"])) for k,m in comp['dims'].items()])
    print("gap",*map(len,comp['gap_by_rater']),comp["gap_both"],"unknown",comp["unknown"])


if __name__=="__main__":
    build()
