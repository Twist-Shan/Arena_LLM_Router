"""Fixed-prompt ordinal agreement and diagnostics. Run from prompt_embedding.

    python panel8/agreement8.py --directory local/panel8

Reads numeric panels and anonymous identifiers only. Never reads prompt text.
"""
import argparse
import csv
import hashlib
import json
import sys
from contextlib import ExitStack
from itertools import combinations, product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "local" / "panel8"
GPT = ROOT / "local" / "panel200"
sys.path.insert(0, str(ROOT))
from panel200.agreement import METRICS, REPS, SEED, div, mean, pair_scores, scalar, summarize


def read_panel(path):
    with np.load(path, allow_pickle=False) as data:
        s = data["scores"].astype(float)
        models, ids, axes = (data[key].astype(str).tolist() for key in ("models", "ids", "axes"))
    if s.ndim != 4 or s.shape[0] < 2 or s.shape[1] < 1 or s.shape[2:] != (len(ids), len(axes)):
        raise ValueError("Expected scores[model>=2, round>=1, prompt, axis]")
    if len(models) != s.shape[0] or any(
            not labels or not all(labels) or len(set(labels)) != len(labels)
            for labels in (models, ids, axes)):
        raise ValueError("Need unique, nonempty model, prompt and axis labels")
    if not np.all(np.isnan(s) | np.isin(s, np.arange(5))):
        raise ValueError("Each raw rating must be an integer from 0 through 4 or NaN")
    return s, models, ids, axes, hashlib.sha256(path.read_bytes()).hexdigest()


def rows(stats):
    yield "overall", stats["overall"]
    yield from stats["by_axis"].items()


def csv_row(out, **data):
    if not out.fieldnames:
        out.fieldnames = list(data)
        out.writeheader()
    out.writerow(data)


def write_summary(out, panel, view, stats, **labels):
    for axis, row in rows(stats):
        values = {k: v for k, v in row.items() if k not in ("ci95", "valid_draws")}
        if "ci95" in row or "model" in labels:
            for metric in METRICS:
                ci = row.get("ci95", {}).get(metric)
                values[metric + "_lo"], values[metric + "_hi"] = ci or (None, None)
                values[metric + "_draws"] = row.get("valid_draws", {}).get(metric)
        csv_row(out, panel=panel, view=view, **labels, axis=axis, **values)


def profile(stats, scores):
    """For each axis, weight raw rounds equally within each equally weighted judge."""
    observed = np.isfinite(scores)
    n = observed.sum(axis=2)
    positives = (scores > 0).sum(axis=2)
    rate = mean(mean(div(positives, n), axis=1))
    avg = mean(mean(mean(scores, axis=2), axis=1))
    for j, (_, row) in enumerate(rows(stats)):
        idx = slice(None) if not j else j-1
        row.update(score_n=int(n[..., idx].sum()), positive_n=int(positives[..., idx].sum()),
                   missing_n=int((~observed)[..., idx].sum()),
                   positive_rate=scalar(rate[j-1] if j else mean(rate)),
                   mean_score=scalar(avg[j-1] if j else mean(avg)))
    return stats


class Average:
    """Accumulate valid draws per metric without retaining every pair's draws."""

    def __init__(self, shape):
        self.total = np.zeros(shape)
        self.n = np.zeros(shape, dtype=np.int32)

    def add(self, values):
        good = np.isfinite(values)
        np.add(self.total, values, out=self.total, where=good)
        self.n += good

    def get(self):
        return div(self.total, self.n)


def agreement(s, models, axes, panel, counts, out):
    m, r, _, d = s.shape
    shape = (len(counts), d, len(METRICS))
    # A mean over fewer than k observed ratings is allowed for a missing cell.
    averages = {f"between_mean{k}": mean(s[:, :k], axis=1)
                for k in sorted({3, 5, r}) if 2 <= k <= r}
    rounds = [f"round_{k+1}" for k in range(r)]
    sources = {key: s[:, k:k+1] for k, key in enumerate(rounds)}
    sources.update(between_single=s, between_same_round=s, within=s)
    sources.update({key: value[:, None] for key, value in averages.items()})
    totals = {key: Average(shape) for key in sources}
    judges = {key: [Average((1, d, len(METRICS))) for _ in models] for key in sources}
    repeats = {}

    def add(view, i, j, v):
        totals[view].add(v)
        for idx in {i, j}:
            judges[view][idx].add(v[:1])

    def pair(view, i, j, a, b, left_round="", right_round=""):
        v, n, active = pair_scores(a, b, counts)
        stats = summarize(v[:1], axes, bootstrap=False)
        for t, (_, row) in enumerate(rows(stats)):
            row.update(n=int(n[t-1] if t else n.sum()),
                       active_n=int(active[t-1] if t else active.sum()))
        write_summary(out["pairs"], panel, view, stats, left=models[i], right=models[j],
                      left_round=left_round, right_round=right_round)
        return v

    # Each round combination is evaluated once. The same draws feed the first,
    # matched-round and all-combinations summaries, and their paired contrasts.
    for i, j in combinations(range(m), 2):
        single = Average(shape)
        for k, h in product(range(r), repeat=2):
            v = pair("single", i, j, s[i, k], s[j, h], k+1, h+1)
            single.add(v)
            if k == h:
                add(rounds[k], i, j, v)
        combined = single.get()
        add("between_single", i, j, combined)
        stats = summarize(combined[:1], axes, bootstrap=False)
        for _, row in rows(stats):
            row.update(n=None, active_n=None)
        write_summary(out["pairs"], panel, "between_single", stats, left=models[i],
                      right=models[j], left_round="all", right_round="all")
        for key, scores in averages.items():
            add(key, i, j, pair(key, i, j, scores[i], scores[j]))

    for key in rounds:
        totals["between_same_round"].add(totals[key].get())
        for i in range(m):
            judges["between_same_round"][i].add(judges[key][i].get())
    for i in range(m):
        within = Average(shape)
        for k, h in combinations(range(r), 2):
            within.add(pair("within", i, i, s[i, k], s[i, h], k+1, h+1))
        repeats[i] = within.get()
        add("within", i, i, repeats[i])

    result, draws = {"by_round": {}}, {}
    for view, scores in sources.items():
        v = totals.pop(view).get()
        stats = profile(summarize(v, axes), scores)
        stats["by_model"] = {}
        for i, model in enumerate(models):
            z = repeats[i] if view == "within" else judges[view][i].get()
            info = profile(summarize(z, axes, bootstrap=(view == "within")), scores[i:i+1])
            stats["by_model"][model] = info
            write_summary(out["judge"], panel, view, info, model=model)
        write_summary(out["axis"], panel, view, stats)
        if view in rounds:
            result["by_round"][view.split("_")[1]] = stats
            if view != rounds[0]:
                continue
            view = "between_first"
        result[view], draws[view] = stats, v
    return result, draws


def diagnostics(s, models, ids, axes, panel, out):
    """A high rate is a descriptive flag. It never removes a score or judge."""
    m, r, n, d = s.shape
    obs = np.isfinite(s)
    positives = s > 0
    valid = obs.sum(axis=2)
    pos = positives.sum(axis=2)
    rates = div(pos, valid)
    only = positives.sum(axis=(0, 1)) == 1
    complete = obs.all(axis=(0, 1))
    flags = []

    def median(x):
        x = x[np.isfinite(x)]
        return float(np.median(x)) if len(x) else np.nan

    for i, model in enumerate(models):
        for k, t in product(range(r), range(d)):
            x = s[i, k, :, t]
            high = rates[i, k, t]
            own = median(np.delete(rates[i, :, t], k))
            others = median(np.delete(rates[:, :, t], i, axis=0))
            unique = positives[i, k, :, t] & only[:, t]
            row = dict(model=model, round=k+1, axis=axes[t], n=int(valid[i, k, t]),
                       missing_n=n-int(valid[i, k, t]), positive_n=int(pos[i, k, t]),
                       positive_rate=scalar(high), mean_score=scalar(mean(x)),
                       **{f"count_{v}": int((x == v).sum()) for v in range(5)},
                       only_positive_observed=int(unique.sum()),
                       only_positive_complete=int((unique & complete[:, t]).sum()),
                       own_other_rounds_median=scalar(own), other_models_median=scalar(others),
                       excess_own=scalar(high-own), excess_others=scalar(high-others),
                       high_vs_own=bool(high-own >= .15-1e-12),
                       high_vs_others=bool(high-others >= .15-1e-12))
            csv_row(out["rounds"], panel=panel, **row)
            if row["high_vs_own"] or row["high_vs_others"]:
                flags.append(row)
    missing = dict(total=s.size, missing_n=int((~obs).sum()),
                   complete_prompts=int(complete.all(axis=1).sum()),
                   by_model_round=(~obs).sum(axis=(2, 3)).tolist(),
                   by_axis=dict(zip(axes, (~obs).sum(axis=(0, 1, 2)).tolist())),
                   affected_ids=[ids[i] for i in np.flatnonzero(~complete.all(axis=1))])
    return dict(missing=missing, high_positive_flags=flags)


def disagreements(s, models, ids, axes, out):
    """Rank prompt-axis cells by the range of judge means, flag incomplete data."""
    scores = mean(s, axis=1)
    complete = np.isfinite(s).all(axis=(0, 1))
    ranked = []
    for p, t in product(range(len(ids)), range(len(axes))):
        x = scores[:, p, t]
        present = x[np.isfinite(x)]
        delta = float(np.ptp(present)) if len(present) > 1 else None
        ranked.append((delta, p, t, len(present)))
    ranked.sort(key=lambda x: (1 if x[0] is None else -x[0], ids[x[1]], axes[x[2]]))
    selected, per_axis, large = set(), dict.fromkeys(axes, 0), 0
    for delta, p, t, count in ranked:
        key, axis = ids[p], axes[t]
        eligible = bool(complete[p, t]) and delta >= 2-1e-10
        large += int(eligible)
        pick = eligible and len(selected) < 20 and key not in selected and per_axis[axis] < 4
        if pick:
            selected.add(key)
            per_axis[axis] += 1
        csv_row(out, anonymous_id=key, axis=axis, spread=delta, models_present=count,
                complete=int(complete[p, t]), review20=int(pick),
                **{name: scalar(scores[i, p, t]) for i, name in enumerate(models)},
                **{f"m{i+1}_scores": " ".join(str(int(v)) if np.isfinite(v) else "?"
                                              for v in s[i, :, p, t]) for i in range(len(models))})
    return dict(complete_cells=int(complete.sum()), two_or_more=large,
                count=len(selected), by_axis=per_axis)


def contrasts(draws, axes):
    result = {}

    def diff(left, right):
        a, b = left.split(".")
        c, d = right.split(".")
        if b in draws[a] and d in draws[c]:
            result[left + " minus " + right] = summarize(draws[a][b]-draws[c][d], axes)

    for panel, views in draws.items():
        for view in views:
            if view.startswith("between_mean"):
                diff(f"{panel}.{view}", f"{panel}.between_single")
                diff(f"{panel}.{view}", f"{panel}.between_first")
        diff(f"{panel}.between_mean5", f"{panel}.between_mean3")
    for view in draws["new"]:
        diff(f"new.{view}", f"gpt.{view}")
    diff("new.between_first", "gpt.between_same_round")
    diff("new.between_single", "gpt.between_same_round")
    diff("new.between_mean5", "gpt.between_mean3")
    return result


def run(directory=DEFAULT, draws=REPS, seed=SEED):
    directory = Path(directory).resolve()
    if directory == GPT.resolve() or draws < 1:
        raise ValueError("Use a separate output directory and at least one bootstrap draw")
    old, old_models, ids, axes, old_sha = read_panel(GPT / "panel.npz")
    if old.shape != (3, 3, 200, 10) or old_sha != json.loads(
            (GPT / "ratings.json").read_text(encoding="utf8"))["panel"]:
        raise ValueError("The reference must be the saved panel200 GPT panel")
    new, models, new_ids, new_axes, sha = read_panel(directory / "panel.npz")
    if set(ids) != set(new_ids) or set(axes) != set(new_axes):
        raise ValueError("The 200 anonymous IDs and 10 axes must match panel200")
    new = new[:, :, [new_ids.index(i) for i in ids]][:, :, :, [new_axes.index(k) for k in axes]]
    n = len(ids)
    rng = np.random.default_rng(seed)
    counts = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=draws)))
    result = dict(seed=seed, bootstrap_draws=draws, prompts=n, axes=axes,
                  common_complete=int(np.sum(np.isfinite(new).all(axis=(0, 1, 3)) &
                                             np.isfinite(old).all(axis=(0, 1, 3)))),
                  notes=[
                      "All anonymous IDs and axes aligned to panel200. No outlier is excluded.",
                      "Use available scores in each mean. Omit missing pairs per axis. Undefined metrics are null.",
                      "QWK uses squared distances and separate marginal distributions. Fractional means stay unrounded.",
                      "Active MAE requires either score > 0. Exact and within1 use tolerance 1e-10.",
                      "Single averages all round combinations per model pair. Same_round averages within each round, then rounds. Within averages repeat pairs per model, then models. Axes receive equal weight last.",
                      "MeanK uses the first K rounds. Model summaries compare to other models except within, which compares the model to itself across rounds.",
                      "Positive rates and mean scores describe each judge's own available scores. Weight rounds equally, then models, then axes. Scores for meanK are model means.",
                      "Positive rate flags indicate at least 15 percentage points above the median of other rounds of that model or all rounds of other models. Descriptive only.",
                      "Prompt bootstrap percentile 95% intervals use identical prompt draws across axes, judges, rounds and panels. Judges and runs fixed. No multiple testing correction.",
                      "Review selects up to 20 distinct IDs with complete cell range >= 2, at most four per axis. Ranges use per-judge means."
                  ])
    samples = {}
    with ExitStack() as stack, threadpool_limits(limits=1):
        out = {}
        for name in ("axis", "pairs", "judge", "rounds", "disagreements"):
            stream = stack.enter_context((directory / f"{name}.csv").open(
                "w", newline="", encoding="utf-8-sig"))
            out[name] = csv.DictWriter(stream, fieldnames=[])
        for key, s, names, digest in (("new", new, models, sha), ("gpt", old, old_models, old_sha)):
            report, samples[key] = agreement(s, names, axes, key, counts, out)
            report.update(models=names, rounds=s.shape[1], input_sha256=digest,
                          **diagnostics(s, names, ids, axes, key, out))
            result[key] = report
        result["contrasts"] = contrasts(samples, axes)
        result["new"]["review"] = disagreements(new, models, ids, axes, out["disagreements"])
    (directory / "agreement.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--draws", type=int, default=REPS)
    args = parser.parse_args()
    report = run(args.directory, args.draws)
    for key in ("new", "gpt"):
        print(key, "missing scores", report[key]["missing"]["missing_n"])
        for view, data in report[key].items():
            if view.startswith("between_") or view == "within":
                print(view, {k: data["overall"][k] for k in (*METRICS, "positive_rate")})
