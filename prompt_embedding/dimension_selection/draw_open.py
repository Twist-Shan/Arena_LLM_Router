"""Sample only normalized prompt IDs. Pass only randomized row keys and questions to annotators."""
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from prepare import DEFAULT, REVISION, digest, prompt_id, split, dump_lines, dump_json

SEED = 8329
LOCAL = BASE / "local"
OUT = LOCAL / "open100"
PERM = {"A": 4871, "B": 7537, "C": 6781}


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def masked(s):
    s = re.sub(r"(?i)[a-z]:\\users\\[^\\\s]+", "[home]", s)
    s = re.sub(r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}", "[email]", s)
    s = re.sub(r"(?i)(?<!\w)(?:sk-[a-z\d_-]{15,}|gh[pousr]_[a-z\d]{15,}|AKIA[A-Z\d]{16})", "[token]", s)
    s = re.sub(r"(?i)\b(password|access.token|api.key)\s*[:=]\s*[^\s,;]{5,}", r"\1=[masked]",s)
    return s


def draw():
    # Ignore values outside the IDs and partitions in this existing index.
    with (LOCAL / "private" / "votes.jsonl").open(encoding="utf8") as f:
        pool = {v["id"] for v in map(json.loads, f) if v["split"] == "train"}
    assert len(pool) == 29951 and all(split(k) == "train" for k in pool)
    excluded = {r["id"] for name in ["calibration", "audit"] for r in records(LOCAL / (name+".jsonl"))}
    assert len(excluded) == 120 and excluded <= pool
    eligible = sorted(pool - excluded)
    keys = random.Random(SEED).sample(eligible, 100)
    assert len(set(keys)) == 100 and not excluded.intersection(keys)
    wanted = set(keys)
    texts = {}
    files = sorted((DEFAULT/"data").glob("train-*.parquet"))
    assert len(files)==7
    for file in files:
        meta = DEFAULT / ".cache/huggingface/download/data" / (file.name + ".metadata")
        if meta.exists() and meta.read_text().splitlines()[0] != REVISION:
            raise RuntimeError("Unexpected revision")
        for batch in pq.ParquetFile(file).iter_batches(batch_size=2048,
                columns=["language","evaluation_order","full_conversation.list.element.user"]):
            for row in batch.to_pylist():
                ts = row["full_conversation"]
                if not ts or len(ts)!=1 or row["language"] not in ("en","zh") or row["evaluation_order"]!=1:
                    continue
                msg = ts[0]["user"] or {}
                parts = msg.get("content") or []
                if msg.get("role")!="user" or not parts or not all(
                        p.get("type")=="text" and isinstance(p.get("text"),str) for p in parts):
                    continue
                s = "\n".join(p["text"] for p in parts)
                k = prompt_id(s)
                if k in wanted:
                    texts.setdefault(k, (s, row["language"]))
    assert set(texts)==wanted
    OUT.mkdir(parents=True,exist_ok=True)
    rows = [{"id":f"P{i:03}", "prompt":masked(texts[k][0])} for i,k in enumerate(keys,1)]
    info = [{"id":r["id"], "sha256":k,"lang":texts[k][1],"masked":r["prompt"]!=texts[k][0]}
            for k,r in zip(keys,rows)]
    lock = OUT/"sample_index.jsonl"
    if lock.exists() and records(lock)!=info:
        raise RuntimeError("A different sample is already frozen here")
    dump_lines(lock,info)
    dump_lines(OUT/"questions.jsonl",rows)
    for name, seed in PERM.items():
        # Stable anonymous IDs enable unambiguous, order-independent joins.
        dump_lines(OUT/f"blind_{name}.jsonl",random.Random(seed).sample(rows,len(rows)))
    report = dict(revision=REVISION,seed=SEED,order_seeds=PERM,unique_train=len(pool),
            excluded=len(excluded),eligible=len(eligible),sampled=len(keys),
            languages=dict(Counter(r["lang"] for r in info)),masked=sum(r["masked"] for r in info),
            sample_fingerprint=digest("\n".join(keys)),
            input_chars=sum(len(r["prompt"]) for r in rows),
            largest=max(len(r["prompt"]) for r in rows))
    dump_json(OUT/"draw.json",report)
    print(report)


if __name__=="__main__":
    draw()
