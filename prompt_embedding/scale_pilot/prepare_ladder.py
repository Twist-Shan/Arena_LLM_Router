"""Generate separately shuffled intensity contrasts, created after the first pilot."""
import json
import random
from prepare_pilot import ROOT, DEST, MODES

SEEDS={"d3":131,"t3":337,"d4":587,"t4":757}


def lineup(name):
    anchors=json.loads((ROOT/"ladder.json").read_text(encoding="utf8"))
    items=[(group,level,prompt) for group,(_, *lines) in enumerate(anchors)
           for level,prompt in enumerate(lines)]
    random.Random(SEEDS[name]).shuffle(items)
    return items


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    for name in SEEDS:
        content=(ROOT/"guide.txt").read_text(encoding="utf8")+"\n"+MODES[name[0]]+"\n"
        for i,(_,_,prompt) in enumerate(lineup(name),1):
            content+=json.dumps({"i":i,"prompt":prompt},ensure_ascii=False)+"\n"
        (DEST/f"{name}.txt").write_text(content,encoding="utf8")
