"""Validate input separation and independent free-text passes, then freeze the material for synthesis."""
from collections import Counter
from hashlib import sha256
import json
import random
from draw_open import LOCAL, OUT, PERM, SEED, digest, records, dump_json
from prepare import prompt_id


def check_sample():
    q = records(OUT/"questions.jsonl")
    meta = records(OUT/"sample_index.jsonl")
    m = json.loads((OUT/"draw.json").read_text(encoding="utf-8"))
    expected = [f"P{k:03}" for k in range(1,101)]
    assert [r["id"] for r in q] == [r["id"] for r in meta] == expected
    assert len({r["prompt"] for r in q}) == 100
    assert all(set(r)=={"id","prompt"} for r in q)
    ids = [r["sha256"] for r in meta]
    assert all(r["masked"] or prompt_id(a["prompt"])==r["sha256"] for a,r in zip(q,meta))
    assert digest("\n".join(ids))==m["sample_fingerprint"]
    train = set()
    with (LOCAL/"private/votes.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads, f):
            if row["split"]=="train":
                train.add(row["id"])
            else:
                assert row["id"] not in ids
    old = {r["id"] for fn in ("calibration","audit") for r in records(LOCAL/(fn+".jsonl"))}
    assert m["eligible"]==len(train-old)==29831
    assert m["seed"]==SEED and not old.intersection(ids)
    assert ids == random.Random(SEED).sample(sorted(train-old),100)
    assert Counter(t["lang"] for t in meta)==m['languages']
    for letter, seed in PERM.items():
        shuffled = records(OUT/f"blind_{letter}.jsonl")
        assert shuffled == random.Random(seed).sample(q,len(q))
    return {v["id"]:v["prompt"] for v in q}


def read_tsv(filename,n):
    data = {}
    for line in (OUT/filename).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = [v.strip() for v in line.split("\t")]
        assert len(row)==n and all(row) and row[0] not in data, (filename, row[0])
        data[row[0]] = row[1] if n == 2 else row[1:]
    return data


def codes(s):
    tokens = [x.strip() for x in s.replace("，",",").split(",")]
    assert all(tokens) and len(set(tokens))==len(tokens),s
    return tokens


def by_question(groups, questions):
    ans = {k:[] for k in questions}
    for name, (_, ids) in groups.items():
        for pid in codes(ids):
            ans[pid].append(name)
    assert all(ans.values()), [k for k,v in ans.items() if not v]
    return ans


def free_text(questions):
    raw, groupings, summary = {},{},{}
    for letter in PERM:
        raw[letter] = read_tsv(f"{letter}.tsv",2)
        assert set(raw[letter]) == set(questions)
        grp = read_tsv(f"{letter}_groups.tsv",3)
        groupings[letter] = by_question(grp, questions)
        summary[letter] = dict(prompts=len(raw[letter]), free_phrases=sum(len(a.split("|")) for a in raw[letter].values()),
                               groups=len(grp), counts={k:len(codes(v[1])) for k,v in grp.items()})
    return raw,groupings,summary


def fingerprint(names):
    return {name:sha256((OUT/name).read_bytes()).hexdigest() for name in names}


def lock(filename, value):
    target = OUT / filename
    if target.exists():
        assert json.loads(target.read_text(encoding="utf8"))==value, "Already locked: " + filename
    else:
        dump_json(target, value)


def freeze():
    questions = check_sample()
    raw, coded, counts = free_text(questions)
    lines = ["\t".join([pid]+[raw[c][pid] for c in PERM]) for pid in questions]
    synthesis = "\n".join(lines) + "\n"
    names = ["questions.jsonl","sample_index.jsonl","draw.json"] + [
        f"{c}{suffix}" for c in PERM for suffix in [".tsv","_groups.tsv"]]
    lock("open_lock.json",dict(files=fingerprint(names),pooled=digest(synthesis),counts=counts))
    (OUT/"pooled.tsv").write_text(synthesis,encoding="utf8",newline="\n")
    print({k:(v["prompts"],v["free_phrases"],v["groups"]) for k,v in counts.items()})


if __name__=="__main__":
    freeze()
