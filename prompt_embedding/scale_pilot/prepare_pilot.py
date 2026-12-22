"""Prepare four blinded sessions using only training calibration items and authored checks."""
import hashlib
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "local" / "scale_pilot"
SEEDS = {"d1":4817,"d2":9283,"t1":7919,"t2":3547}
MODES = {
    "d": "直接为每个维度选最合适的一个整数等级。每个维度填一个 0–4 的数字，无法判断用 ?。",
    "t": "逐维回答四个是非问题。1 该能力有特定帮助吗？2 是否会明显影响完成质量？3 是否属于任务核心要求？4 欠缺它是否足以使整体不合格？依次用1表示是、0表示否，每维填四位，无法判断用????。请分别判断每个问题，保留原始判断。"
}


def materials():
    src = ROOT.parent / "local" / "calibration.jsonl"
    items = [json.loads(s) for s in src.read_text(encoding="utf-8").split("\n") if s]
    assert len(items) == 20
    tasks = {}
    for idx,item in enumerate(items):
        text = re.sub(r"(?i)[A-Z]:\\Users\\[^\r\n]+", "[local path]",item["prompt"])
        text = re.sub(r"\S+@\S+\.\S+", "[address]", text)
        tasks[f"q{idx+1:02}"] = text
    anchors = json.loads((ROOT/"anchors.json").read_text(encoding="utf-8"))
    for i,(_,low,high,paraphrase) in enumerate(anchors):
        for key,prompt in zip(("L","H","P"),(low,high,paraphrase)):
            tasks[f"s{i:02}{key}"]=prompt
    return tasks


def shuffled(session):
    items = list(materials().items())
    random.Random(SEEDS[session]).shuffle(items)
    return items


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    for session in SEEDS:
        guide=(ROOT/"guide.txt").read_text(encoding="utf-8")
        content=guide+"\n"+MODES[session[0]]+"\n"
        for i,(key,prompt) in enumerate(shuffled(session),start=1):
            content+=json.dumps({"i":i,"prompt":prompt},ensure_ascii=False)+"\n"
        (DEST/f"{session}.txt").write_text(content,encoding="utf-8")
