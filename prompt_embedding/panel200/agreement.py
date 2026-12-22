"""Agreement on prompt scores. Run from prompt_embedding with python panel200/agreement.py."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

DEFAULT = Path(__file__).resolve().parents[1] / "local" / "panel200"
METRICS = ("exact", "within1", "mae", "active_mae", "qwk")
SEED, REPS = 8293, 3000


def div(x, n):
    return np.divide(x, n, out=np.full_like(x, np.nan, dtype=float), where=n > 0)


def mean(x, axis=0):
    return div(np.nansum(x, axis=axis), np.isfinite(x).sum(axis=axis))


def scalar(x):
    return float(x) if np.isfinite(x) else None


def pair_scores(a, b, counts):
    """Inputs (prompts, dimensions). Output (draws including original, dimensions, metrics)."""
    good = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(good, a, 0.), np.where(good, b, 0.)
    gap = np.abs(a-b)
    active = (a > 0) | (b > 0)
    obs = np.column_stack((good, good & (gap <= 1e-10), good & (gap <= 1+1e-10),
                           gap, active, gap*active, a, b, a*a+b*b, gap*gap))
    n, same, near, mae, na, da, sx, sy, second, squared = np.split(counts @ obs, 10, axis=1)
    # Expected squared distance when drawing the two scores independently from their marginals.
    expected = second - 2*div(sx*sy, n)
    kappa = 1 - div(squared, np.where(expected > n*1e-12, expected, 0.))
    metrics = np.stack((div(same, n), div(near, n), div(mae, n), div(da, na), kappa), axis=-1)
    return metrics, n[0].astype(int), na[0].astype(int)


def summarize(values, axes, bootstrap=True):
    def one(z):
        out = {key: scalar(z[0, j]) for j, key in enumerate(METRICS)}
        if bootstrap:
            out.update(ci95={}, valid_draws={})
            for j, key in enumerate(METRICS):
                v = z[1:, j]
                v = v[np.isfinite(v)]
                out["valid_draws"][key] = len(v)
                out["ci95"][key] = (np.quantile(v, [.025, .975]).tolist()
                                     if len(v) and out[key] is not None else None)
        return out
    return {"overall": one(mean(values, axis=1)),
            "by_axis": {key: one(values[:, j]) for j, key in enumerate(axes)}}


def compare(pairs, axes, counts):
    """An unweighted mean over valid pairs per axis, then over axes."""
    detail = []
    shape = (len(counts), len(axes), len(METRICS))
    totals, usable = np.zeros(shape), np.zeros(shape, dtype=int)
    for left, right, a, b in pairs:
        v, n, na = pair_scores(a, b, counts)
        totals += np.nan_to_num(v)
        usable += np.isfinite(v)
        stats = summarize(v[:1], axes, bootstrap=False)
        stats["overall"].update(n=int(n.sum()), active_n=int(na.sum()))
        for j, key in enumerate(axes):
            stats["by_axis"][key].update(n=int(n[j]), active_n=int(na[j]))
        detail.append(dict(left=left, right=right, **stats))
    average = div(totals, usable)
    return dict(pairs=detail, **summarize(average, axes)), average


def profile(z, axes):
    def one(x):
        x = x[np.isfinite(x)]
        return dict(n=len(x), positive_rate=float((x > 0).mean()) if len(x) else None,
                    mean=float(x.mean()) if len(x) else None)
    return dict(overall=one(z), by_axis={key: one(z[..., j]) for j, key in enumerate(axes)})


def analyze(scores, models, axes, draws=REPS, seed=SEED):
    m, r, n, d = scores.shape
    if min(m, r, n, d) < 1 or m < 2 or m != len(set(models)) or d != len(set(axes)):
        raise ValueError("Need at least two distinct models and uniquely named dimensions")
    if not np.all(np.isnan(scores) | ((scores >= 0) & (scores <= 4))):
        raise ValueError("Scores must be in [0,4] or NaN")
    present = np.isfinite(scores).any(axis=(2, 3))
    if not present[:, 0].all():
        raise ValueError("First round must be available for every model")
    rng = np.random.default_rng(seed)
    counts = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=draws)))
    first = scores[:, 0]
    pooled = mean(scores, axis=1)

    def between(z):
        return compare(((models[i], models[j], z[i], z[j]) for i, j in combinations(range(m), 2)),
                       axes, counts)
    single, original = between(first)
    multiple, averaged = between(pooled)
    profiles, by_model, within = {}, {}, []
    for i, model in enumerate(models):
        rounds = np.flatnonzero(present[i])
        profiles[model] = dict(rounds=(rounds+1).tolist(), first=profile(first[i], axes),
                               all_ratings=profile(scores[i], axes), mean_scores=profile(pooled[i], axes))
        if len(rounds) < 2:
            continue
        pairs = ((int(j+1), int(k+1), scores[i, j], scores[i, k]) for j, k in combinations(rounds, 2))
        by_model[model], v = compare(pairs, axes, counts)
        within.append(v)
    within_summary = mean(within) if within else np.full_like(original, np.nan)
    return dict(models=models, axes=axes, prompts=n, seed=seed, bootstrap_draws=draws,
                notes=[
                    "Scores are ordinal 0 to 4. MAE and quadratic weights assume equally spaced levels.",
                    "Comparisons omit missing pairs separately for each axis. Means use finite ratings only.",
                    "Exact and within1 use tolerance 1e-10. Active MAE uses pairs with either score above zero.",
                    "QWK = 1 - paired MSE / independent-marginal MSE. On fractional means this is its continuous extension, without rounding.",
                    "Zero expected disagreement, no observations or no active observations return null for the respective metric.",
                    "Average over valid pairs per axis, then over axes. Within-model repeats are paired in all combinations, averaged per model before averaging over models.",
                    "Mean-minus-first contrasts the two summaries. Missingness may change their support. Exact matches depend on score granularity.",
                    "Percentile intervals resample whole prompts, jointly across models, rounds and dimensions. Models and sampling runs are fixed. No multiplicity adjustment."
                ], profiles=profiles, between_first=single, between_mean=multiple,
                mean_minus_first=summarize(averaged-original, axes),
                within=dict(by_model=by_model, **summarize(within_summary, axes)))


def run(directory=DEFAULT):
    path = directory / "panel.npz"
    with np.load(path, allow_pickle=False) as f:
        scores = f["scores"].astype(float)
        models, axes, ids = (f[k].astype(str).tolist() for k in ("models", "axes", "ids"))
    if scores.ndim != 4 or scores.shape[::2] != (len(models), len(ids)) or scores.shape[3] != len(axes):
        raise ValueError("Expected scores[model, round, prompt, axis]")
    if len(set(ids)) != len(ids):
        raise ValueError("Prompt IDs must be unique")
    with threadpool_limits(limits=1):
        result = analyze(scores, models, axes)
    result["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / "agreement.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    with (directory / "agreement.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["axis", *["first_"+k for k in METRICS], "mean_mae", "mean_qwk", "within_mae",
                      "within_qwk", *["first_positive_rate_"+k for k in models]])
        for key in axes:
            row = [key] + [result["between_first"]["by_axis"][key][k] for k in METRICS]
            row += [result[name]["by_axis"][key][k] for name in ("between_mean", "within") for k in ("mae", "qwk")]
            row += [result["profiles"][model]["first"]["by_axis"][key]["positive_rate"] for model in models]
            out.writerow(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    stats = run(parser.parse_args().directory)
    for section in ("between_first", "between_mean", "within", "mean_minus_first"):
        print(section, stats[section]["overall"])
