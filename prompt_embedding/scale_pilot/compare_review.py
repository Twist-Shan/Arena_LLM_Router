"""Summarize one offline annotator's ratings against each of the two judge protocols."""
import argparse
import json
from statistics import mean

from analyze_pilot import decode, DIMS, SEEDS
from build_review import batch


def compare(rows):
    info = batch()
    ids = {x["id"] for x in info["items"]}
    if not rows or len({r["rater"] for r in rows}) != 1 or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Expected unique items, one reviewer, at least one row")
    cells = []
    for row in rows:
        if (row["version"] != info["version"] or row["id"] not in ids or row["source"] != "human"
                or row["repeat"] != 1 or set(row["scores"]) != set(DIMS)):
            raise ValueError("Use the four-axis pilot export for this calibration batch")
        for i, dim in enumerate(DIMS):
            v = row["scores"][dim]
            if v is None:
                continue
            if type(v) is not int or not 0 <= v <= 4:
                raise ValueError("Expected 0 to 4 or null")
            cells.append((row["id"], i, v))
    scores = {s: decode(s)[0] for s in SEEDS}
    result = {"items": len(rows), "unrated_items": len(ids) - len(rows),
              "unknown_cells": len(rows) * len(DIMS) - len(cells)}
    for name, key in [("direct", "d"), ("questions", "t")]:
        pairs = [(q, DIMS[i], v, mean(scores[key + k][q][i] for k in "12")) for q, i, v in cells]
        groups = {}
        for axis in ("all", *DIMS):
            subset = [x for x in pairs if axis == "all" or x[1] == axis]
            errors = [abs(z - h) for _, _, h, z in subset]
            groups[axis] = dict(n=len(errors), mean_abs=mean(errors) if errors else None,
                                core_disagreements=[[q,d] for q,d,h,z in subset if (h>=3) != (z>=3)],
                                large_gaps=[[q,d] for q,d,h,z in subset if abs(z-h)>=2])
        result[name] = groups
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=argparse.FileType("r", encoding="utf-8-sig"))
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(s) for s in args.export if s.strip()]), indent=2))
