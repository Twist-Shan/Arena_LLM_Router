"""Offline ten-axis review of the original open100. See HUMAN.md. Standard library only."""
import argparse
from collections import Counter
import csv
import hashlib
import html
from itertools import combinations
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
OPEN = ROOT / "local/open100"
OUT = ROOT / "local/logloss_pilot"
RULES = ROOT / "ten_dimensions"
SUMMARY = ROOT / "local/ten_dimensions/summary.json"
AXES = "KRMIFEGCVQ"
SEED = 71437


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load():
    questions = OPEN / "questions.jsonl"
    q_hash = digest(questions.read_bytes())
    check(q_hash == json.loads(read(OPEN / "open_lock.json"))["files"][questions.name],
          "Open sample changed")
    prompts = [json.loads(line) for line in read(questions).splitlines()]
    ids = [f"P{i:03}" for i in range(1, 101)]
    check([r["id"] for r in prompts] == ids and all(set(r) == {"id", "prompt"} for r in prompts),
          "Expected the original 100 prompts")
    summary = json.loads(read(SUMMARY))
    check(summary["axes"] == AXES and [r["id"] for r in summary["cases"]] == ids,
          "Summary axes or IDs differ")
    runs = [OPEN / f"ten_{k}.tsv" for k in "abc"]
    for path in [RULES / "protocol.txt", RULES / "rubric.tsv", *runs]:
        check(digest(path.read_bytes()) == summary["hashes"][path.name], f"Changed {path.name}")
    sources = [dict(csv.reader(read(path).splitlines(), delimiter="\t")) for path in runs]
    cases = {r["id"]: r for r in summary["cases"]}
    for pid, row in cases.items():
        codes = [s[pid] for s in sources]
        check(codes == row["codes"] and all(re.fullmatch("[0-4?]{10}", c) for c in codes), pid)
        cols = {k: sorted(v) for k, v in zip(AXES, zip(*codes)) if "?" not in v}
        check(row["score"] == "".join(cols.get(k, "???")[1] for k in AXES)
              and row["big"] == "".join(k for k, v in cols.items() if int(v[2])-int(v[0]) >= 2)
              and row["switch"] == "".join(k for k, v in cols.items() if v[0] < "3" <= v[2]),
              f"Summary flags or median changed for {pid}")
    return {r["id"]: r["prompt"] for r in prompts}, cases, q_hash


def draw(cases):
    rng = random.Random(SEED)
    features = {pid: {(flag, key) for flag in ("big", "switch") for key in row[flag]}
                for pid, row in cases.items()}
    seen = Counter()
    remaining = list(cases)
    rng.shuffle(remaining)
    picked = {}
    for switch, big, n in [(True, True, 6), (True, False, 3), (False, True, 3)]:
        for _ in range(n):
            pool = [pid for pid in remaining if bool(cases[pid]["switch"]) == switch
                    and bool(cases[pid]["big"]) == big]

            def priority(pid):
                f = features[pid]
                return (sum(seen[x] == 0 for x in f), len(f), -sum(seen[x] for x in f))

            pid = max(pool, key=priority)
            seen.update(features[pid])
            picked[pid] = "targeted"
            remaining.remove(pid)
    picked.update(dict.fromkeys(rng.sample(remaining, 8), "random"))
    order = list(picked)
    rng.shuffle(order)
    return {f"T{i:02}": dict(id=pid, group=picked[pid]) for i, pid in enumerate(order, 1)}


def mask_local(text):
    # Same local path, identifier and URL exclusions as dimension_selection/report_open.py.
    text = re.sub(r"(?m)^[\w.-]+@[\w.-]+(?=\s)", "[local account]", text)
    text = re.sub(r"(?m)^\w+_\d{12,}\s*", "[local ID] ", text)
    text = re.sub(r"(?i)(?:https?://|www\.)[^\s\"'<>]+", "[link]", text)
    text = re.sub(r"(?i)(?:[a-z]:\\users\\|/(?:users|home)/)[^\s\\/]+", "[local home]", text)
    return re.sub(r"[\w.+-]+@[\w.-]+\.\w+", "[email]", text)


def render(data, protocol):
    page = read(ROOT / "review_template.html")
    start = page.index('<p class="hint">0 不需要')
    end = page.index('</div>', start)
    page = page[:start] + """<p class="hint">0 无关 · 1 略有帮助 · 2 明显有用 · 3 核心之一 · 4 验收底线 · ? 无法判断</p>
          <details open><summary>完整评分规则</summary><div class="hint rules">""" + html.escape(protocol) + """
? 示例　若只有“我现在该怎么做”且没有可辨认的情境，Q 可评 4，其余无从判断的项选 ?。
页面自动记录匿名编号和各项分数，导出时生成 JSONL，无需手写制表符。</div></details>
        """ + page[end:]
    payload = json.dumps(data, ensure_ascii=True).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    replacements = {
        "</style>": """summary{cursor:pointer;color:var(--green);margin-top:6px}
.rules{white-space:pre-wrap;margin-top:7px}
.dim{align-items:flex-start}.choices{flex-wrap:wrap}
@media(max-width:1170px){.dim{display:block}.choices{margin-top:7px}}
</style>""",
        "[0,1,2].includes(v)": "[0,1,2,3,4].includes(v)",
        "[0,1,2,null]": "[0,1,2,3,4,null]",
        'v===null?"无法判断"': 'v===null?"?"',
        "label.append(title,desc);": r"""label.append(title,desc);
    const details=document.createElement("details"),head=document.createElement("summary"),examples=document.createElement("div");
    head.textContent="边界与示例";
    examples.className="hint rules";
    examples.textContent=[d.boundary,...d.examples.map((s,i)=>i+"　"+s),"?　题面信息不足以判断此项"].join("\n");
    details.append(head,examples);label.append(details);""",
        "wrapper.append(radio,text);": """wrapper.title=v===null?"题面信息不足以判断此项":d.examples[v];
      radio.setAttribute("aria-label",text.textContent+" "+wrapper.title);
      wrapper.append(radio,text);""",
        "row&&ids.has(row.id)": "row&&row.batch_id===batch_id&&ids.has(row.id)",
        'id,version,source:"human"': 'id,version,batch_id,source:"human"',
        "__REVIEW_DATA__": payload,
    }
    for before, after in replacements.items():
        check(page.count(before) == (2 if before.startswith("id,version") else 1), "Template changed")
        page = page.replace(before, after)
    return page


def build():
    questions, cases, q_hash = load()
    rows = list(csv.reader(read(RULES / "rubric.tsv").splitlines(), delimiter="\t"))[1:]
    check("".join(r[0] for r in rows) == AXES and all(len(r) == 9 for r in rows), "Unexpected rubric")
    dims = [dict(key=k, label=k+"　"+name, hint=q, boundary=b, examples=ex)
            for k, name, q, b, *ex in rows]
    protocol = read(RULES / "protocol.txt").strip()
    mapping = draw(cases)
    items = [dict(id=t, prompt=mask_local(questions[r["id"]])) for t, r in mapping.items()]
    version = "ten-v0.2-review1"
    batch = digest(json.dumps([version, items, mapping, dims, protocol]).encode())[:16]
    data = dict(batch_id=batch, version=version, dims=dims, items=items)
    page = render(data, protocol)
    plan = dict(batch_id=batch, version=version, seed=SEED, questions_sha256=q_hash,
                summary_sha256=digest(SUMMARY.read_bytes()), page_sha256=digest(page.encode()),
                mapping=mapping)
    return page, plan, cases


def read_export(path, plan, *, expected_source="human"):
    check(expected_source in ("human","simulated_ai"),"Unknown source")
    scores = {}
    rater = None

    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), "Duplicate JSON field")
        return result

    for i, line in enumerate(read(path).splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line, object_pairs_hook=unique)
        error = f"Invalid review row {i} in {path.name}"
        check(isinstance(r, dict) and set(r) == {"batch_id", "version", "rater", "source", "repeat",
                                                 "note", "id", "scores"}, error)
        check(r["source"] == expected_source and type(r["repeat"]) is int and r["repeat"] == 1
              and r["version"] == plan["version"] and r["batch_id"] == plan["batch_id"]
              and isinstance(r["rater"], str) and re.fullmatch(r"[\w-]{1,32}", r["rater"])
              and rater in (None, r["rater"]) and isinstance(r["note"], str)
              and isinstance(r["id"], str) and r["id"] in plan["mapping"] and r["id"] not in scores, error)
        rater = r["rater"]
        s = r["scores"]
        check(isinstance(s, dict) and set(s) == set(AXES) and
              all(v is None or (type(v) is int and 0 <= v <= 4) for v in s.values()), error)
        scores[r["id"]] = "".join("?" if s[k] is None else str(s[k]) for k in AXES)
    check(scores, "Empty export")
    return rater, scores


def metrics(pairs):
    valid = [(int(a), int(b)) for a, b in pairs if a != "?" and b != "?"]
    n = len(valid)
    return dict(total=len(pairs), comparable=n, unknown_left=sum(a == "?" for a, _ in pairs),
                unknown_right=sum(b == "?" for _, b in pairs),
                exact=sum(a == b for a, b in valid), gap2=sum(abs(a-b) >= 2 for a, b in valid),
                core_disagree=sum((a >= 3) != (b >= 3) for a, b in valid),
                mae=sum(abs(a-b) for a, b in valid)/n if n else None)


def compare(files, plan, cases):
    reviews = {}
    for path in files:
        name, scores = read_export(path, plan)
        check(name not in reviews, "Supply one export per distinct rater")
        reviews[name] = scores
    mapping = plan["mapping"]
    llm = {t: [*cases[r["id"]]["codes"], cases[r["id"]]["score"]] for t, r in mapping.items()}

    def comparisons(a, b):
        result = {}
        for group in ("all", "targeted", "random"):
            ids = [t for t, r in mapping.items() if t in a and t in b and group in ("all", r["group"])]
            result[group] = dict(n_questions=len(ids), axes={
                k: metrics([(a[t][j], b[t][j]) for t in ids]) for j, k in enumerate(AXES)})
        return result

    return dict(batch_id=plan["batch_id"], axes=AXES, raw_scores=reviews,
                missing={k: sorted(set(mapping)-set(v)) for k, v in reviews.items()},
                llm_order=["A", "B", "C", "median"], llm_scores=llm,
                human_vs_llm={k: {label: comparisons(v, {t: values[j] for t, values in llm.items()})
                                  for j, label in enumerate(("A", "B", "C", "median"))}
                              for k, v in reviews.items()},
                human_pairs=[dict(left=a, right=b, results=comparisons(reviews[a], reviews[b]))
                             for a, b in combinations(reviews, 2)])


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="*", type=Path)
    args = parser.parse_args()
    page, plan, cases = build()
    page_path, plan_path = OUT / "review.html", OUT / "review_plan.json"
    if not args.exports:
        OUT.mkdir(parents=True, exist_ok=True)
        page_path.write_bytes(page.encode())
        plan_path.write_bytes(encode(plan))
        print(f"Prepared {len(plan['mapping'])} items in {page_path}")
        return
    check(plan == json.loads(read(plan_path)) and page_path.read_bytes() == page.encode(),
          "Page or sample differs from the frozen plan")
    result = compare(args.exports, plan, cases)
    content = encode(result)
    dest = OUT / f"human_comparison_{digest(content)[:12]}.json"
    if dest.exists():
        check(dest.read_bytes() == content, "Conflicting output")
    else:
        with dest.open("xb") as f:
            f.write(content)
    print(f"Compared {len(args.exports)} reviewer(s), completed {list(map(len, result['raw_scores'].values()))}")
    print(dest)


if __name__ == "__main__":
    main()
