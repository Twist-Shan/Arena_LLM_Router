"""Build blind prompt-only batches from the local Arena 140K parquet release."""
import argparse
import os
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import unicodedata
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DEFAULT = Path(os.environ.get("ARENA_DATA_DIR", HERE / "local" / "raw" / "arena-human-preference-140k")).expanduser().resolve()
REVISION = "6322995ab34d7c2693e3f47dd13fa5caa0789a74"
SEED = 1729


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_id(prompt):
    # Preserve case, internal whitespace and indentation. No automatic paraphrase grouping.
    return digest(unicodedata.normalize("NFC", prompt.replace("\r\n", "\n")).strip())


def split(pid):
    n = int(digest(f"{SEED}|{pid}")[:12], 16) % 100
    return "train" if n < 80 else "dev" if n < 90 else "test"


def source_rows(folder, stats):
    files = sorted((folder / "data").glob("train-*.parquet"))
    if len(files) != 7:
        raise ValueError(f"Expected 7 original parquet files in {folder / 'data'}")
    columns = ["id", "evaluation_session_id", "evaluation_order", "winner", "model_a",
               "model_b", "language", "full_conversation.list.element.user", "category_tag"]
    for path in files:
        meta = folder / ".cache/huggingface/download/data" / (path.name + ".metadata")
        if meta.exists() and meta.read_text().splitlines()[0] != REVISION:
            raise ValueError(f"Unexpected source revision for {path.name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                stats["all"] += 1
                if row["evaluation_order"] != 1:
                    continue
                stats["first_vote"] += 1
                turns = row["full_conversation"]
                if not turns or len(turns) != 1:
                    continue
                stats["first_vote_single_turn"] += 1
                if row["winner"] not in ("model_a", "model_b"):
                    continue
                stats["decisive"] += 1
                if not row["model_a"] or not row["model_b"] or row["model_a"] == row["model_b"]:
                    continue
                msg = turns[0]["user"] or {}
                parts = msg.get("content") or []
                if msg.get("role") != "user" or not parts or any(
                    p.get("type") != "text" or not isinstance(p.get("text"), str) for p in parts
                ):
                    continue
                prompt = "\n".join(p["text"] for p in parts)
                if not prompt.strip():
                    continue
                stats["usable"] += 1
                yield prompt_id(prompt), prompt, row


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_lines(path, items):
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def prepare(folder, out):
    stats, langs, criteria, partitions = Counter(), Counter(), Counter(), Counter()
    all_ids, names, sessions = set(), set(), set()
    eligible, votes = {}, []
    present = 0
    for pid, text, row in source_rows(folder, stats):
        sid = row["evaluation_session_id"]
        if not sid or sid in sessions:
            raise ValueError("Check repeated or missing first-vote sessions before splitting")
        sessions.add(sid)
        all_ids.add(pid)
        lang = row["language"]
        langs[lang] += 1
        names.update((row["model_a"], row["model_b"]))
        if lang not in ("en", "zh"):
            continue
        eligible.setdefault(pid, (text, lang))
        part = split(pid)
        partitions[part] += 1
        tags = (row["category_tag"] or {}).get("criteria_v0.1") or {}
        if len(tags) == 7 and all(isinstance(value, bool) for value in tags.values()):
            present += 1
            criteria.update(key for key, value in tags.items() if value)
        votes.append({"id": pid, "battle": row["id"], "split": part,
                      "a": row["model_a"], "b": row["model_b"],
                      "y": int(row["winner"] == "model_a")})
    if stats["all"] != 135634:
        raise ValueError("Unexpected Arena release size")
    rng = random.Random(SEED)
    train = sorted(k for k in eligible if split(k) == "train")
    warm = [k for lang in ["en", "zh"] for k in rng.sample(
        [p for p in train if eligible[p][1] == lang], 10)]
    rng.shuffle(warm)
    audit = rng.sample(sorted(set(train) - set(warm)), 100)
    out.mkdir(parents=True, exist_ok=True)
    restricted = out / "private"
    restricted.mkdir(exist_ok=True)
    dump_lines(restricted / "votes.jsonl", votes)
    summary = dict(revision=REVISION, seed=SEED, filters=dict(stats),
                   unique_prompts=len(all_ids), models=len(names), languages=langs.most_common(12),
                   en_zh_votes=len(votes), en_zh_unique=len(eligible),
                   en_zh_prompts_by_split=dict(Counter(map(split, eligible))),
                   en_zh_votes_by_split=dict(partitions), en_zh_complete_criteria_rows=present,
                   en_zh_criterion_true_counts=dict(criteria), batches={})
    for name, ids in [("calibration", warm), ("audit", audit)]:
        items = [{"id": k, "prompt": eligible[k][0]} for k in ids]
        dump_lines(out / f"{name}.jsonl", items)
        summary["batches"][name] = dict(count=len(ids), languages=dict(Counter(eligible[k][1] for k in ids)))
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def render(out):
    rubric = json.loads((HERE / "rubric.json").read_text(encoding="utf-8"))
    html = (HERE / "review_template.html").read_text(encoding="utf-8")
    assert html.count("__REVIEW_DATA__") == 1
    for name in ["calibration", "audit"]:
        raw = (out / f"{name}.jsonl").read_text(encoding="utf-8")
        items = [json.loads(line) for line in raw.split("\n") if line]
        assert all(set(row) == {"id", "prompt"} and prompt_id(row["prompt"]) == row["id"] for row in items)
        batch = dict(rubric, batch_id=name + "-" + digest(raw)[:10], items=items)
        payload = json.dumps(batch, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        (out / f"{name}.html").write_text(html.replace("__REVIEW_DATA__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=HERE / "local")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-only", action="store_true")
    mode.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        prepare(args.source, args.out)
    if not args.data_only:
        render(args.out)
