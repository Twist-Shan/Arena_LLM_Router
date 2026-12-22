"""Follow-up intermediate intensity contrasts; inspect one target axis per prompt."""
import json
from statistics import mean
from prepare_ladder import ROOT, DEST, SEEDS, lineup


def run():
    tests=json.loads((ROOT/"ladder.json").read_text(encoding="utf8"))
    by_run={}
    flips=0
    for name in SEEDS:
        lines=(ROOT/"ratings"/(name+".txt")).read_text(encoding="utf-8").splitlines()
        assert len(lines)==len(lineup(name))==32
        table=[[None]*4 for row in tests]
        for n,((k,l,_),line) in enumerate(zip(lineup(name),lines),1):
            num,*fields=line.split()
            assert int(num)==n and len(fields)==4
            field=fields["FEIC".index(tests[k][0])]
            if name[0]=="t":
                assert all(len(x)==4 and set(x)<=set("01") for x in fields)
                flips+=sum("01" in x for x in fields)
                field=field.count("1")
            assert int(field) in range(5)
            table[k][l]=int(field)
        by_run[name]=table
    report={"raw":by_run,"ordinal_inconsistencies":flips}
    for mode in ("d","t"):
        x,y=by_run[mode+"3"],by_run[mode+"4"]
        match=[a==b for u,v in zip(x,y) for a,b in zip(u,v)]
        means=[[mean([a,b]) for a,b in zip(u,v)] for u,v in zip(x,y)]
        report[mode]=dict(agree=sum(match),n=len(match),scores=means,
                    adjacent_up=sum(a<b for row in means for a,b in zip(row,row[1:])),
                    adjacent_tie=sum(a==b for row in means for a,b in zip(row,row[1:])),
                    adjacent_down=sum(a>b for row in means for a,b in zip(row,row[1:])),
                    avg_by_condition=list(map(mean,zip(*means))))
    print(report)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"ladder_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
