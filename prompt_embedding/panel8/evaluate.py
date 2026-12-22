"""Evaluate the blinded panel on the frozen Arena development votes.

Run from prompt_embedding with python -s panel8/evaluate.py [--verify].
--directory contains panel.npz. Explicit prefixes get separate output directories.
No development annotations enter the features, averaging or fitted parameters.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "panel200"))
from agreement import mean
from all200 import estimate
from losses import AXES, REF, RIDGE, WIDTH, predict, replay, shared_design
from common import arguments, dump, fit, read, reference, sha

DEFAULT = ROOT / "local" / "panel8"
GPT = ROOT / "local" / "panel200" / "panel.npz"
FIELDS = ("alpha", "mu", "scale", "keep", "coef", "gate")
PRIMARY = ("all_mean", "across_avg")
BOOT_SEED = 5741


def read_panel(path):
    with np.load(path, allow_pickle=False) as panel:
        labels, models, axes = (panel[k].astype(str).tolist() for k in ("ids", "models", "axes"))
        scores = panel["scores"].astype(float)
    if len(labels) != 200 or len(set(labels)) != 200 or axes != list(AXES):
        raise ValueError("Expected 200 unique training IDs and axes " + AXES)
    if not models or len(set(models)) != len(models) or scores.ndim != 4:
        raise ValueError("Expected unique model names and a four-dimensional panel")
    if scores.shape != (len(models), scores.shape[1], 200, WIDTH):
        raise ValueError("Expected scores[model, round, prompt, axis]")
    if not (np.isnan(scores) | ((scores >= 0) & (scores <= 4) & (scores == np.floor(scores)))).all():
        raise ValueError("Scores must be integers in [0, 4] or NaN")
    return labels, models, scores / 4.


def prepare(source, rows, prior, models=None, rounds=None):
    labels, names, x = read_panel(source)
    m = len(names) if models is None else models
    r = x.shape[1] if rounds is None else rounds
    if not 1 <= m <= len(names) or r not in (1, 3, 5) or r > x.shape[1]:
        raise ValueError("Requested models or rounds are unavailable")
    x = x[:m, :r]
    lookup = {row["id"]: i for i, row in enumerate(rows[:5000]) if row["part"] == "train"}
    if not set(labels) <= set(lookup):
        raise ValueError("Panel contains non-training IDs")
    indices = [lookup[label] for label in labels]
    keys = [rows[i]["key"] for i in indices]
    model_ids = {f"m{i+1}": name for i, name in enumerate(names[:m])}
    round_ids = [f"r{j+1}" for j in range(r)]
    targets = {"old": prior[indices]}
    groups = {}
    for i, model in enumerate(model_ids):
        members = [model + "_" + rep for rep in round_ids]
        targets.update(zip(members, x[i]))
        groups[model + "_single_avg"] = members
        if r >= 3:
            targets[model + "_mean3"] = mean(x[i, :3], 0)
        targets[model + "_mean"] = mean(x[i], 0)
    for j, rep in enumerate(round_ids):
        targets[rep + "_mean"] = mean(x[:, j], 0)
        groups[rep + "_single_avg"] = [model + "_" + rep for model in model_ids]
    groups["single_avg"] = [model + "_" + rep for model in model_ids for rep in round_ids]
    groups["across_avg"] = [rep + "_mean" for rep in round_ids]
    groups["within_avg"] = [model + "_mean" for model in model_ids]
    if r >= 3:
        groups["within3_avg"] = [model + "_mean3" for model in model_ids]
        targets["all_mean3"] = mean([targets[k] for k in groups["within3_avg"]], 0)
    # First average valid repeats for each model. Each available model then gets one vote.
    targets["all_mean"] = mean([targets[k] for k in groups["within_avg"]], 0)

    # Sensitivity analysis for abstentions and filters. For each prompt and axis, keep the
    # same judges in all five rounds, requiring that each contributing judge scored all five.
    if r==5:
        fixed=np.where(np.isfinite(x).all(1,keepdims=True),x,np.nan)
        groups["matched_across_avg"]=[]
        for j,rep in enumerate(round_ids):
            name="matched_"+rep
            targets[name]=mean(fixed[:,j],0)
            groups["matched_across_avg"].append(name)
        targets["matched_mean"]=mean(mean(fixed,1),0)

    previous_ids, gpt_models, gpt = read_panel(GPT)
    if set(labels) != set(previous_ids):
        raise ValueError("The panel must use the same 200 IDs as panel200")
    order = [previous_ids.index(label) for label in labels]
    groups["gpt_across_avg"] = []
    for j in range(gpt.shape[1]):
        name = f"gpt_r{j+1}_mean"
        targets[name] = mean(gpt[:, j], 0)[order]
        groups["gpt_across_avg"].append(name)
    missing = {k: np.isnan(z).sum(0).tolist() for k, z in targets.items()}
    for k, counts in missing.items():
        if max(counts) > len(labels)-2:
            raise ValueError(f"{k} has fewer than two known training prompts on an axis")
    meta = dict(models=model_ids, rounds=r, gpt_models=gpt_models, axes=AXES, n_prompts=len(labels),
                excluded=[], coordinate_unknown=missing, loss_averages=groups,
                missing_policy="Mean of known ratings by coordinate within each model, then equal "
                               "weight across available models. Omit any remaining unknowns only "
                               "from that coordinate's kernel fit.")
    return keys, targets, meta


def kernels(data, keys, targets, anchor_id):
    """Batch all200.estimate by identical sets of known coordinates across fits."""
    if len(targets) == 1:
        return [estimate(data, keys, targets[0], anchor_id)]
    stacked = np.column_stack(targets)
    groups = defaultdict(list)
    for j in range(stacked.shape[1]):
        groups[tuple(np.flatnonzero(np.isfinite(stacked[:, j])))].append(j)
    rank = {k: i for i, k in enumerate(anchor_id)}
    raw = np.empty((len(data[0]), stacked.shape[1]))
    alpha = np.zeros((len(keys)+1, stacked.shape[1]))
    for known, cols in groups.items():
        labels = {keys[i]: stacked[i, cols] for i in known}
        z, state = predict(data[0], data[5], data[7] >= 0, labels)
        pos = [rank[k] for k in state["anchor_id"]] + [len(keys)]
        raw[:, cols] = z
        alpha[np.ix_(pos, cols)] = state["alpha"]
    return list(zip(np.hsplit(raw, len(targets)), np.hsplit(alpha, len(targets))))


def signature(data, keys):
    """A cache hit requires identical votes, features, key order and fitting code."""
    checksum = hashlib.sha256(sha(REF).encode())
    for path in (ROOT / "panel200" / "losses.py", ROOT / "panel200" / "all200.py",
                 ROOT / "coverage_full" / "infer.py", ROOT / "difficulty_pilot" / "compare.py",
                 ROOT / "logloss_pilot" / "fit.py", ROOT / "embedding_pilot" / "probe.py"):
        checksum.update(sha(path).encode())
    for a in (*data[:8], np.asarray(keys)):
        checksum.update(str((a.shape, a.dtype)).encode())
        checksum.update(np.ascontiguousarray(a).view(np.uint8))
    return checksum.hexdigest()


def save_npz(path, **contents):
    with NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".npz", delete=False) as stream:
        np.savez(stream, **contents)
    Path(stream.name).replace(path)


def train(data, keys, targets, cache, stamp, workers):
    ids, x, tr = data[0], data[5], data[7] >= 0
    selected = set(keys)
    src = {pid: i for i, pid in enumerate(ids) if tr[i] and pid in selected}
    anchor_id = np.array(list(src), dtype="S64")
    cache.mkdir(exist_ok=True)
    paths = {}
    todo = {}
    for k, z in targets.items():
        token = hashlib.sha256(stamp.encode() + z.tobytes()).hexdigest()
        path = cache / (token + ".npz")
        paths[k] = path
        if not path.exists():
            todo.setdefault(path, k)
    start = time.perf_counter()
    print(f"{len(targets)} targets, {len(todo)} new fits", flush=True)
    # Each worker owns its mutable design. Never share a solver across concurrent fits.
    weights, solve = shared_design(data, tr)
    weights.update(anchor_id=anchor_id, anchor=x[list(src.values())])
    if todo:
        inputs = kernels(data, keys, [targets[k] for k in todo.values()], anchor_id)
        tasks = list(zip(todo.items(), inputs))
        jobs = min(workers, len(tasks))
        solvers = [solve] + [shared_design(data, tr)[1] for _ in range(jobs-1)]

        def run(i):
            for (path, k), (raw, alpha) in tasks[i::jobs]:
                pred, state = solvers[i](raw)
                save_npz(path, target=targets[k], pred=pred, alpha=alpha, **state)
                print(f"Fitted {k} at {time.perf_counter()-start:.1f}s", flush=True)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(run, range(jobs)))
    preds = {"shared": reference(data, ~tr)}
    for k, path in paths.items():
        with np.load(path, allow_pickle=False) as item:
            np.testing.assert_allclose(item["target"], targets[k], atol=0, rtol=0, equal_nan=True)
            preds[k] = item["pred"]
            weights.update({k + "_" + v: item[v] for v in FIELDS})
    return preds, weights


def intervals(group, count, values):
    """Same prompt draws as fit.paired_intervals, expressed as multiplicities."""
    totals = np.column_stack([np.bincount(group, weights=v) for v in values])
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.empty((fit.BOOT, len(values)))
    for i in range(0, fit.BOOT, 250):
        batch = draws[i:i+250]
        freq = np.stack([np.bincount(rng.integers(len(count), size=len(count)), minlength=len(count))
                         for _ in range(len(batch))]).astype(float)
        batch[:] = (freq @ totals) / (freq @ count)[:, None]
    return np.quantile(draws, [.025, .975], axis=0).T


def statistics(data, preds, meta):
    dev = data[7] < 0
    ids, y = data[0][dev], data[3][dev]
    loss = {k: fit.nll(y, v) for k, v in preds.items()}
    for k, names in meta["loss_averages"].items():
        loss[k] = np.mean([loss[n] for n in names], 0)
    pairs = [PRIMARY, ("all_mean", "single_avg"), ("within_avg", "single_avg"),
             ("across_avg", "single_avg"), ("all_mean", "within_avg"),
             ("across_avg", "within_avg"), ("r1_mean", "gpt_r1_mean"),
             ("across_avg", "gpt_across_avg"), ("all_mean", "gpt_across_avg")]
    if meta["rounds"] >= 3:
        pairs += [("all_mean", "all_mean3"), ("all_mean3", "across_avg"),
                  ("within_avg", "within3_avg"), ("all_mean3", "gpt_across_avg")]
    if meta["rounds"] == 5:
        pairs += [("matched_mean","matched_across_avg"),("within3_avg","single_avg")]
    for m in meta["models"]:
        pairs += [(m+"_mean", m+"_single_avg"), (m+"_mean", m+"_r1"), ("all_mean", m+"_mean")]
        if meta["rounds"] >= 3:
            pairs += [(m+"_mean", m+"_mean3"), (m+"_mean3", m+"_single_avg")]
    for j in range(1, meta["rounds"]+1):
        pairs += [(f"r{j}_mean", f"r{j}_single_avg"), ("all_mean", f"r{j}_mean")]
    pairs += [(k, ref) for k in loss for ref in ("shared", "old", "single_avg") if k != ref]
    pairs = list(dict.fromkeys(pairs))
    diff = [loss[a]-loss[b] for a, b in pairs]
    assert np.isfinite(diff).all() and fit.BOOT == 3000
    _, group = np.unique(ids, return_inverse=True)
    count = np.bincount(group)
    ci = intervals(group, count, [*loss.values(), *diff])
    deltas = {" minus ".join(pair): dict(delta=float(diff[i].mean()), ci=ci[len(loss)+i].tolist())
              for i, pair in enumerate(pairs)}
    return dict(**meta, train_votes=int((~dev).sum()), dev_votes=len(y), dev_prompts=len(count),
                ridge=RIDGE, bootstrap_seed=BOOT_SEED, bootstrap_draws=fit.BOOT,
                bootstrap_unit="Development prompt, fixed fits, paired 95% percentile intervals",
                estimand="Natural log loss per vote. _mean averages scores before fitting, "
                         "_mean3 uses the first three rounds, _avg averages losses after fitting. "
                         "shared is the frozen baseline, old uses the original N labels on 200 IDs.",
                primary=" minus ".join(PRIMARY), loss={k: float(v.mean()) for k, v in loss.items()},
                loss_ci95=dict(zip(loss, ci[:len(loss)].tolist())),
                prompt_equal={k: float((np.bincount(group, weights=v)/count).mean())
                              for k, v in loss.items()}, deltas=deltas)


def write_tables(out, report):
    with (out / "loss.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["name", "loss", "ci95_low", "ci95_high", "prompt_equal"])
        for k, v in report["loss"].items():
            w.writerow([k, v, *report["loss_ci95"][k], report["prompt_equal"][k]])
    with (out / "deltas.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["left", "right", "delta", "ci95_low", "ci95_high", "primary"])
        for k, v in report["deltas"].items():
            w.writerow([*k.split(" minus "), v["delta"], *v["ci"], k == report["primary"]])


def main(directory=DEFAULT, models=None, rounds=None, workers=2, verify=False):
    if workers < 1:
        raise ValueError("--workers must be positive")
    source = directory / "panel.npz"
    hashes = dict(panel_sha256=sha(source), reference_sha256=sha(REF), gpt_sha256=sha(GPT))
    data, _, rows, reps = arguments()
    keys, targets, meta = prepare(source, rows, reps["N"][:5000], models, rounds)
    ids, tr = data[0], data[7] >= 0
    assert tr.sum() == 31456 and (~tr).sum() == 3808 and len(set(ids[~tr])) == 3610
    assert len(set(keys)) == 200 and set(keys) <= set(ids[tr]) and set(keys).isdisjoint(ids[~tr])
    suffix = "" if models is None and rounds is None else f"_m{len(meta['models'])}_r{meta['rounds']}"
    out = directory / ("evaluation" + suffix)
    stamp = signature(data, keys)
    meta.update(**hashes, fit_sha256=stamp)
    if not verify:
        preds, weights = train(data, keys, targets, directory / "evaluation_cache", stamp, workers)
        report = statistics(data, preds, meta)
        assert hashes == dict(panel_sha256=sha(source), reference_sha256=sha(REF), gpt_sha256=sha(GPT))
        out.mkdir(exist_ok=True)
        save_npz(out / "loss_weights.npz", **weights)
        save_npz(out / "loss_predictions.npz", dev_id=ids[~tr].astype("S64"), **preds)
        write_tables(out, report)
        dump(out / "loss.json", report)
    report = read(out / "loss.json")
    assert all(report[k] == v for k, v in meta.items())
    with np.load(out / "loss_weights.npz") as weights, np.load(out / "loss_predictions.npz") as saved:
        replay(data, keys, weights, saved, report)
        if verify:
            preds = {k: saved[k] for k in ("shared", *targets)}
            assert statistics(data, preds, meta) == report
    print("Verified", out, report["primary"], report["deltas"][report["primary"]], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--models", type=int, help="Take the first N models")
    parser.add_argument("--rounds", type=int, choices=(1, 3, 5), help="Take the first N rounds")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent fits, each with its own design")
    parser.add_argument("--verify", action="store_true", help="Reconstruct saved logits and paired intervals")
    with threadpool_limits(limits=1):
        main(**vars(parser.parse_args()))
