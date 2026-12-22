"""Offline learning curves for fixed, nested training prompt samples.

Run from prompt_embedding: python -s -B panel5000/evaluate.py [--sizes 100 200]
The input directory contains targets_N.npz with ids, raw and rank. With no
--sizes, use all available planned sizes. Subset runs also retain valid cached
points in the summary. --verify reconstructs logits and intervals without fitting.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lapack
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panel8 import evaluate as e
from common import context, lines, OUT as FULL, PRIOR

DEFAULT = ROOT / "local" / "panel5000"
SIZES = (100, 200, 500, 1000, 2000, 3000, 4000, 5000)
METHODS = ("raw", "rank")
BLOCK = 512


def inputs():
    """Only the signed ID/key mappings are needed from earlier rating waves."""
    rows = []
    for folder in (PRIOR, FULL):
        lock = e.read(folder / "lock.json")
        assert e.sha(folder / "index.jsonl") == lock["files"]["index.jsonl"]
        rows.extend(lines(folder / "index.jsonl"))
    assert lock["prev_lock"] == e.sha(PRIOR / "lock.json")
    assert len({r["id"] for r in rows}) == len({r["key"] for r in rows}) == len(rows) == 8610
    train = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["rank"])
    assert [r["rank"] for r in train] == list(range(1, 5001))
    data, _ = context(train + [r for r in rows if r["part"] == "dev"])
    tr = data[7] >= 0
    assert tr.sum() == 31456 and (~tr).sum() == 3808 and len(set(data[0][~tr])) == 3610
    return data, {r["id"]: r["key"] for r in train}


def read_targets(path, n, lookup):
    digest = e.sha(path)
    with np.load(path, allow_pickle=False) as f:
        labels = f["ids"].astype(str)
        if labels.shape != (n,) or len(set(labels)) != n or not set(labels) <= set(lookup):
            raise ValueError(f"{path.name} must contain {n} distinct training IDs")
        if "axes" in f and "".join(f["axes"].astype(str).ravel()) != e.AXES:
            raise ValueError(f"Unexpected axes in {path.name}")
        a = [f[m].astype(float) for m in METHODS]
        if any(x.shape != (n, e.WIDTH) for x in a):
            raise ValueError(f"{path.name} requires raw and rank with shape ({n}, {e.WIDTH})")
    y = np.column_stack(a)
    if not (np.isnan(y) | ((y >= 0) & (y <= 1))).all():
        raise ValueError("Expected values in [0,1] or NaN")
    if np.min(np.isfinite(y).sum(0)) < 2:
        raise ValueError("At least two observed prompts are needed per method and axis")
    assert e.sha(path) == digest
    return labels, [lookup[k] for k in labels], y, digest


def coefficients(anchor, target):
    """One exact inverse for all coordinates, including coordinate-wise exclusions.

    For A=(K+I)^-1 and v=A1, B=A-vv'/sum(v) is the upper block of the
    inverse with a free intercept. Deleting missing rows M replaces B on
    observed rows by its Schur complement in B_MM. The diagonal of that
    complement gives exact leave-one-out predictions for observed rows.
    """
    n = len(anchor)
    # Store just one n-by-n float64 matrix (200 MB at n=5000) in LAPACK layout.
    h = np.empty((n, n), dtype=float, order="F")
    np.matmul(anchor, anchor.T, out=h)
    for i in range(0, n, BLOCK):
        block = h[:, i:i+BLOCK]
        block *= .5 * (1. + block)
    h.flat[::n+1] += 1.
    factor, info = lapack.dpotrf(h, lower=1, clean=0, overwrite_a=1)
    if info:
        raise ArithmeticError(f"Kernel Cholesky failed ({info})")
    a, info = lapack.dpotri(factor, lower=1, overwrite_c=1)
    if info:
        raise ArithmeticError(f"Kernel inversion failed ({info})")
    for i in range(n):
        a[i, i+1:] = a[i+1:, i]
    v = a.sum(axis=1)
    s = v.sum()
    diag = np.diag(a) - v*v/s
    assert s > 0 and diag.min() > 0
    y = np.nan_to_num(target)
    b = v @ y / s
    alpha = a @ (y-b)
    loo = y - alpha/diag[:, None]
    groups = defaultdict(list)
    for j in range(target.shape[1]):
        if np.isnan(target[:, j]).any():
            groups[tuple(np.flatnonzero(np.isnan(target[:, j])))].append(j)
    for absent, cols in groups.items():
        miss = np.array(absent)
        keep = np.ones(n, dtype=bool)
        keep[miss] = False
        cross = a[:, miss] - np.outer(v/s, v[miss])
        chol = cho_factor(cross[miss], lower=True)
        correction = cho_solve(chol, alpha[np.ix_(miss, cols)])
        alpha[:, cols] -= cross @ correction
        b[cols] -= v[miss] @ correction / s
        removed = np.ix_(miss, cols)
        np.testing.assert_allclose(alpha[removed], 0., rtol=0, atol=1e-10)
        alpha[removed] = 0.
        adjusted = diag - np.einsum("ij,ji->i", cross, cho_solve(chol, cross.T))
        assert np.min(adjusted[keep]) > 0
        observed = np.ix_(keep, cols)
        loo[observed] = target[observed] - alpha[observed]/adjusted[keep, None]
        # Imputing -correction on missing rows makes their fitted alpha exactly
        # zero. These rows get the ordinary prediction, not an additional deletion.
        loo[removed] = -correction
    return np.vstack([alpha, b]), loo


def kernel_features(data, keys, target):
    ids, x, tr = data[0], data[5], data[7] >= 0
    pos = {k: i for i, k in enumerate(keys)}
    src = {k: i for i, k in enumerate(ids) if tr[i] and k in pos}
    assert set(src) == set(keys) and not set(keys).intersection(ids[~tr])
    anchor = x[list(src.values())]
    anchor_id = np.array(list(src), dtype="S64")
    # For dense missing patterns, grouping by observed subsets bounds the size
    # of corrections. This is the original coverage_full.infer.predict path.
    if np.isnan(target).sum(0).max() > BLOCK:
        pieces = e.kernels(data, keys, np.hsplit(target, 2), anchor_id)
        proxy, alpha = (np.column_stack(v) for v in zip(*pieces))
    else:
        alpha, loo = coefficients(anchor, target[[pos[k] for k in src]])
        proxy = np.empty((len(x), target.shape[1]))
        for i in range(0, len(x), BLOCK):
            sim = x[i:i+BLOCK] @ anchor.T
            sim *= .5 * (1. + sim)
            proxy[i:i+BLOCK] = sim @ alpha[:-1] + alpha[-1]
        which = {k: j for j, k in enumerate(src)}
        for j, k in enumerate(ids):
            if k in which:
                proxy[j] = loo[which[k]]
        np.clip(proxy, 0., 1., out=proxy)
        # Compare the full small-sample feature matrix, including repeated votes
        # for anchors and all missingness masks, to the original implementation.
        if len(keys) <= 200:
            pieces = e.kernels(data, keys, np.hsplit(target, 2), anchor_id)
            for actual, expected in zip((proxy, alpha), zip(*pieces)):
                np.testing.assert_allclose(actual, np.column_stack(expected), atol=1e-10, rtol=0)
    return proxy, dict(anchor=anchor, anchor_id=anchor_id, alpha=alpha)


def fit_point(data, keys, target, model, threads):
    state, solve = model
    with threadpool_limits(limits=threads, user_api="blas"):
        proxy, kernel = kernel_features(data, keys, target)
    alpha = kernel.pop("alpha")
    out = dict(**state, **kernel)
    for j, method in enumerate(METHODS):
        sl = slice(j*e.WIDTH, (j+1)*e.WIDTH)
        pred, fields = solve(proxy[:, sl])
        name = f"{method}_{len(keys)}"
        out[name] = pred
        out[name+"_alpha"] = alpha[:, sl]
        out.update({name+"_"+k: v for k, v in fields.items()})
    return out


def replay_point(data, keys, point, shared):
    """Bound the memory footprint of the independent panel200 logit replay."""
    dev = np.flatnonzero(data[7] < 0)
    np.testing.assert_array_equal(point["dev_id"], data[0][dev].astype("S64"))
    names = [f"{m}_{len(keys)}" for m in METHODS]
    for i in range(0, len(dev), BLOCK):
        sl = slice(i, i+BLOCK)
        part = tuple(x[dev[sl]] for x in data[:8])
        pred = {"shared": shared[sl], **{k: point[k][sl] for k in names}}
        loss = {k: float(e.fit.nll(part[3], v).mean()) for k, v in pred.items()}
        pred["dev_id"] = point["dev_id"][sl]
        e.replay(part, keys, point, pred, dict(loss=loss, deltas={}, loss_averages={}))


def statistics(data, preds, points, stamp):
    dev = data[7] < 0
    ids, y = data[0][dev], data[3][dev]
    sizes = sorted(map(int, points))
    loss = {k: e.fit.nll(y, v) for k, v in preds.items()}
    pairs = []
    for i, n in enumerate(sizes):
        pairs.append((f"rank_{n}", f"raw_{n}"))
        for m in METHODS:
            k = f"{m}_{n}"
            pairs.append((k, "shared"))
            for ref in (sizes[0], 200, sizes[max(i-1, 0)]):
                if ref in sizes and ref != n:
                    pairs.append((k, f"{m}_{ref}"))
    pairs = list(dict.fromkeys(pairs))
    diff = [loss[a]-loss[b] for a, b in pairs]
    _, group = np.unique(ids, return_inverse=True)
    count = np.bincount(group)
    assert e.fit.BOOT == 3000 and len(count) == 3610 and np.isfinite(diff).all()
    ci = e.intervals(group, count, [*loss.values(), *diff])
    deltas = {" minus ".join(pair): dict(delta=float(diff[i].mean()), ci=ci[len(loss)+i].tolist())
              for i, pair in enumerate(pairs)}
    return dict(sizes=sizes, planned_sizes=list(SIZES), points=points, fit_sha256=stamp,
                reference_sha256=e.sha(e.REF), axes=e.AXES, ridge=e.RIDGE, kernel_ridge=1.,
                train_votes=int((~dev).sum()), dev_votes=len(ids), dev_prompts=len(count),
                bootstrap_seed=e.BOOT_SEED, bootstrap_draws=e.fit.BOOT,
                bootstrap_unit="Development prompts with fixed fits, paired 95% percentile intervals",
                estimand="Natural log loss per vote on fixed nested training samples. "
                         "Omit missing scores per coordinate, leave each labeled prompt out of "
                         "its own kernel prediction, then clip predictions to [0,1].",
                loss={k: float(v.mean()) for k, v in loss.items()},
                loss_ci95=dict(zip(loss, ci[:len(loss)].tolist())), loss_averages={},
                prompt_equal={k: float((np.bincount(group, weights=v)/count).mean())
                              for k, v in loss.items()}, primary=None, deltas=deltas)


def summarize(out, data, preds, points, stamp, verify):
    report = statistics(data, preds, points, stamp)
    arrays = dict(dev_id=data[0][data[7] < 0].astype("S64"), **preds)
    if not verify:
        e.save_npz(out / "loss_predictions.npz", **arrays)
        e.write_tables(out, report)
        tmp = out / "loss.json.tmp"
        e.dump(tmp, report)
        tmp.replace(out / "loss.json")
    assert e.read(out / "loss.json") == report
    with np.load(out / "loss_predictions.npz", allow_pickle=False) as saved:
        assert set(saved.files) == set(arrays)
        for k, v in arrays.items():
            np.testing.assert_array_equal(saved[k], v)
    return report


def run(directory=DEFAULT, sizes=None, verify=False, threads=4):
    if threads < 1:
        raise ValueError("--threads must be positive")
    out = directory / "evaluation"
    sources = {n: directory / f"targets_{n}.npz" for n in SIZES}
    requested = set(sizes) if sizes else {n for n in SIZES if sources[n].is_file()}
    if not requested or not requested <= set(SIZES):
        raise ValueError(f"No valid targets selected in {directory}")
    for n in requested:
        if not sources[n].is_file():
            raise FileNotFoundError(sources[n])
    if not verify:
        out.mkdir(exist_ok=True)
    data, lookup = inputs()
    stamp = hashlib.sha256((e.signature(data, list(lookup.values())) + e.sha(Path(__file__))
                            + e.sha(Path(e.__file__))).encode()).hexdigest()
    tr = data[7] >= 0
    dev_id = data[0][~tr].astype("S64")
    preds = {"shared": e.reference(data, ~tr)}
    points, model = {}, None
    prefix = np.empty(0, dtype=str)
    start = time.monotonic()
    for n in SIZES:
        path = out / f"point_{n}.npz"
        if n not in requested and not (path.exists() and sources[n].is_file()):
            continue
        labels, keys, target, digest = read_targets(sources[n], n, lookup)
        cached = False
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                cached = str(saved["fit_sha256"]) == stamp and str(saved["target_sha256"]) == digest
        if not cached and n not in requested:
            continue
        if not np.array_equal(labels[:len(prefix)], prefix):
            raise ValueError(f"Training ID order for N={n} is not nested")
        prefix = labels
        if not cached:
            if verify:
                raise ValueError(f"Missing or stale cached fit at N={n}")
            if model is None:
                model = e.shared_design(data, tr)
            state = fit_point(data, keys, target, model, threads)
            assert e.sha(sources[n]) == digest
            e.save_npz(path, fit_sha256=stamp, target_sha256=digest, ids=labels, dev_id=dev_id, **state)
            del state
        with np.load(path, allow_pickle=False) as saved:
            point = {k: saved[k] for k in saved.files}
        np.testing.assert_array_equal(point["ids"], labels)
        replay_point(data, keys, point, preds["shared"])
        for m in METHODS:
            k = f"{m}_{n}"
            preds[k] = point[k]
        points[str(n)] = dict(target_sha256=digest, file=path.name, sha256=e.sha(path),
                              unknown={m: np.isnan(v).sum(0).tolist()
                                       for m, v in zip(METHODS, np.hsplit(target, 2))})
        del point
        print(f"N={n} {'cached' if cached else 'fitted'}, replay verified, "
              f"{time.monotonic()-start:.1f}s", flush=True)
        if not verify and not cached:
            summarize(out, data, preds, points, stamp, False)
    report = summarize(out, data, preds, points, stamp, verify)
    print("Verified", report["sizes"], report["loss"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES)
    parser.add_argument("--threads", type=int, default=4, help="BLAS threads for the kernel only")
    parser.add_argument("--verify", action="store_true", help="Read-only replay and bootstrap checks")
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))
