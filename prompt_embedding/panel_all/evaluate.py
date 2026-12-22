"""Extend the saved eight-point learning curve to all training prompts, offline.

Run from prompt_embedding: python -s -B panel_all/evaluate.py [--sizes 10000]
Use --verify for read-only replay, or --self-test for a synthetic solver check.
The old points are read in place and never refitted. Each new point has an
independent kernel checkpoint and a downstream checkpoint.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from panel5000 import evaluate as base
from panel_all import exact_kernel as kernel
from common import normalized

e = base.e
DEFAULT = ROOT / "local" / "panel_all"
PLAN = HERE / "plan.json"
SIZES = tuple(e.read(PLAN)["sizes"])
NEW = SIZES[len(base.SIZES):]
assert SIZES[:len(base.SIZES)] == base.SIZES and NEW == (10000, 20000, 29951)


def inputs(directory):
    data, legacy = base.inputs()
    old_stamp = hashlib.sha256((e.signature(data, list(legacy.values())) + e.sha(Path(base.__file__))
                                + e.sha(Path(e.__file__))).encode()).hexdigest()
    manifest = e.read(directory / "manifest.json")
    assert manifest["index_sha"] == e.sha(directory / "index.jsonl")
    assert manifest["plan_sha"] == e.sha(PLAN)
    rows = base.lines(directory / "index.jsonl")
    assert all(row["part"] == "train" and row["rank"] == i for i, row in enumerate(rows, 1))
    lookup = {row["id"]: row["key"] for row in rows}
    ids, tr = data[0], data[7] >= 0
    assert len(rows) == len(lookup) == len(set(lookup.values())) == SIZES[-1]
    assert set(lookup.values()) == set(ids[tr]) and not set(lookup.values()).intersection(ids[~tr])
    assert all(legacy[row["id"]] == row["key"] for row in rows[:5000])
    stamp = hashlib.sha256((old_stamp + manifest["index_sha"] + manifest["plan_sha"]
                            + e.sha(Path(kernel.__file__)) + e.sha(Path(__file__))).encode()).hexdigest()
    return data, lookup, old_stamp, stamp


def archive(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def current(path, stamp, digest):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as f:
        return str(f["fit_sha256"]) == stamp and str(f["target_sha256"]) == digest


def legacy_points(data, lookup, old_stamp, out):
    old = base.DEFAULT / "evaluation"
    report = e.read(old / "loss.json")
    assert report["fit_sha256"] == old_stamp and report["sizes"] == list(base.SIZES)
    assert report["reference_sha256"] == e.sha(e.REF)
    dev = data[7] < 0
    preds = {"shared": e.reference(data, dev)}
    saved = archive(old / "loss_predictions.npz")
    np.testing.assert_array_equal(saved["dev_id"], data[0][dev].astype("S64"))
    np.testing.assert_array_equal(saved["shared"], preds["shared"])
    points = {}
    for n in base.SIZES:
        row = report["points"][str(n)]
        path = old / row["file"]
        assert e.sha(path) == row["sha256"]
        labels, keys, _, digest = base.read_targets(base.DEFAULT / f"targets_{n}.npz", n, lookup)
        assert digest == row["target_sha256"] and current(path, old_stamp, digest)
        np.testing.assert_array_equal(labels, list(lookup)[:n])
        point = archive(path)
        np.testing.assert_array_equal(labels, point["ids"])
        base.replay_point(data, keys, point, preds["shared"])
        for m in base.METHODS:
            k = f"{m}_{n}"
            np.testing.assert_array_equal(point[k], saved[k])
            np.testing.assert_allclose(e.fit.nll(data[3][dev], point[k]).mean(),
                                       report["loss"][k], rtol=0, atol=1e-12)
            preds[k] = point[k]
        points[str(n)] = dict(row, file=Path(os.path.relpath(path, out)).as_posix(), reused=True)
    print("Replayed all eight saved points", flush=True)
    return preds, points


def proxies(data, anchor, order, alpha, loo):
    selected = order >= 0
    features = np.empty((len(order), loo.shape[1]))
    # All votes for the same training prompt receive the same held-out estimate.
    features[selected] = loo[order[selected]]
    features[~selected] = kernel.predict(data[5][~selected], anchor, alpha)
    return np.clip(features, 0., 1., out=features)


def fit_downstream(data, keys, anchor, alpha, features):
    # Allocate the large signed design only after the temporary factor is closed.
    state, solve = e.shared_design(data, data[7] >= 0)
    out = dict(**state, anchor=anchor, anchor_id=np.asarray(keys, dtype="S64"))
    for j, method in enumerate(base.METHODS):
        sl = slice(j*e.WIDTH, (j+1)*e.WIDTH)
        name = f"{method}_{len(keys)}"
        out[name], params = solve(features[:, sl])
        out[name+"_alpha"] = alpha[:, sl]
        out.update({name+"_"+k: v for k, v in params.items()})
    return out


def extension(data, preds, directory, out, lookup, n, stamp, threads, block, verify):
    path, cache = out / f"point_{n}.npz", out / f"kernel_{n}.npz"
    source = directory / f"targets_{n}.npz"
    labels, keys, target, digest = base.read_targets(source, n, lookup)
    np.testing.assert_array_equal(labels, list(lookup)[:n])
    ids, tr = data[0], data[7] >= 0
    index = {k: i for i, k in enumerate(ids) if tr[i]}
    anchor = data[5][[index[k] for k in keys]]
    rank = {k: i for i, k in enumerate(keys)}
    order = np.array([rank.get(k, -1) for k in ids])
    assert np.all(tr[order >= 0]) and len(set(order[order >= 0])) == n
    ready = current(cache, stamp, digest)
    fitted = current(path, stamp, digest)
    if verify and not (ready and fitted):
        raise ValueError(f"Missing or stale checkpoint at N={n}")
    start = time.monotonic()
    with threadpool_limits(limits=threads, user_api="blas"):
        if not ready:
            alpha, loo, checks = kernel.coefficients(anchor, target, out, block)
            assert e.sha(source) == digest
            e.save_npz(cache, fit_sha256=stamp, target_sha256=digest, ids=labels,
                       alpha=alpha, loo=loo, diagnostics=json.dumps(checks, allow_nan=False))
            print(f"N={n} kernel checkpoint verified and saved", flush=True)
        cp = archive(cache)
        np.testing.assert_array_equal(cp["ids"], labels)
        alpha, loo = cp["alpha"], cp["loo"]
        checks = json.loads(str(cp["diagnostics"]))
        if ready and (verify or not fitted):
            kernel.residuals(anchor, target, alpha, loo)
        features = proxies(data, anchor, order, alpha, loo) if verify or not fitted else None
    kernel_hash = e.sha(cache)
    if not fitted:
        state = fit_downstream(data, keys, anchor, alpha, features)
        assert e.sha(source) == digest
        e.save_npz(path, fit_sha256=stamp, target_sha256=digest, kernel_sha256=kernel_hash,
                   ids=labels, dev_id=ids[~tr].astype("S64"), **state)
        del state
    point = archive(path)
    assert str(point["kernel_sha256"]) == kernel_hash
    np.testing.assert_array_equal(point["ids"], labels)
    np.testing.assert_array_equal(point["anchor"], anchor)
    np.testing.assert_array_equal(point["anchor_id"].astype(str), keys)
    with threadpool_limits(limits=threads, user_api="blas"):
        base.replay_point(data, keys, point, preds["shared"])
    unknown = {}
    for j, method in enumerate(base.METHODS):
        name = f"{method}_{n}"
        sl = slice(j*e.WIDTH, (j+1)*e.WIDTH)
        np.testing.assert_array_equal(point[name+"_alpha"], alpha[:, sl])
        if verify and np.any(features[tr, sl].std(0) > 1e-9):
            _, mu, scale, keep = normalized(features[:, sl], tr)
            for key, value in (("mu", mu), ("scale", scale), ("keep", keep)):
                np.testing.assert_allclose(point[name+"_"+key], value, rtol=0, atol=1e-10)
        preds[name] = point[name]
        unknown[method] = np.isnan(target[:, sl]).sum(0).tolist()
    print(f"N={n} {'cached' if fitted else 'fitted'}, replay verified, "
          f"{time.monotonic()-start:.1f}s", flush=True)
    return dict(file=path.name, sha256=e.sha(path), target_sha256=digest, unknown=unknown,
                kernel_file=cache.name, kernel_sha256=kernel_hash, diagnostics=checks, reused=False)


def summarize(out, data, preds, points, stamp, verify):
    report = base.statistics(data, preds, points, stamp)
    report.update(planned_sizes=list(SIZES), primary=f"rank_{SIZES[-1]} minus raw_{SIZES[-1]}",
                  plan_sha256=e.sha(PLAN), solver="Float64 blocked Cholesky and exact inverse diagonal")
    # All original comparisons, including vs 200 and previous point, are in base.statistics.
    pairs = [(f"{m}_{n}", f"{m}_5000") for n in report["sizes"] if n > 5000 for m in base.METHODS]
    dev = data[7] < 0
    if pairs:
        _, group = np.unique(data[0][dev], return_inverse=True)
        y = data[3][dev]
        diff = [e.fit.nll(y, preds[a])-e.fit.nll(y, preds[b]) for a, b in pairs]
        ci = e.intervals(group, np.bincount(group), diff)
        for pair, v, bounds in zip(pairs, diff, ci):
            report["deltas"][" minus ".join(pair)] = dict(delta=float(v.mean()), ci=bounds.tolist())
    arrays = dict(dev_id=data[0][dev].astype("S64"), **preds)
    if not verify:
        e.save_npz(out / "loss_predictions.npz", **arrays)
        e.write_tables(out, report)
        tmp = out / "loss.json.tmp"
        e.dump(tmp, report)
        tmp.replace(out / "loss.json")
    assert e.read(out / "loss.json") == report
    saved = archive(out / "loss_predictions.npz")
    assert set(saved) == set(arrays)
    for k, v in arrays.items():
        np.testing.assert_array_equal(saved[k], v)
    return report


def run(directory=DEFAULT, sizes=None, verify=False, threads=8, block=kernel.BLOCK):
    if threads < 1 or not 1 <= block <= 3072:
        raise ValueError("Use a positive BLAS thread count and block size in 1..3072")
    out = directory / "evaluation"
    if not verify:
        out.mkdir(exist_ok=True)
    data, lookup, old_stamp, stamp = inputs(directory)
    preds, points = legacy_points(data, lookup, old_stamp, out)
    requested = set(sizes) if sizes else {n for n in NEW if (directory / f"targets_{n}.npz").exists()}
    # Preserve earlier completed extensions on a later single-point run.
    for n in NEW:
        if n not in requested and not (out / f"point_{n}.npz").exists():
            continue
        if not (directory / f"targets_{n}.npz").is_file():
            raise FileNotFoundError(directory / f"targets_{n}.npz")
        points[str(n)] = extension(data, preds, directory, out, lookup, n, stamp, threads, block, verify)
        if not verify:
            summarize(out, data, preds, points, stamp, False)
    report = summarize(out, data, preds, points, stamp, verify)
    print("Verified", report["sizes"], report["loss"], flush=True)
    if report["primary"] in report["deltas"]:
        print(report["primary"], report["deltas"][report["primary"]], flush=True)
    return report


def self_test():
    rng = np.random.default_rng(5779)
    with TemporaryDirectory(prefix="panel_kernel_test_") as tmp:
        for n, block in ((61, 19), (773, 128)):
            x = rng.normal(size=(n, 48))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            y = rng.uniform(size=(n, 20))
            y[2:5, 1:5] = np.nan
            y[:2, 3:6] = np.nan
            y[:n-2, 7] = np.nan
            if n > 650:
                y[:400, 8] = y[320:, 9] = np.nan
            exact, loo = base.coefficients(x, y)
            got, pred, _ = kernel.coefficients(x, y, tmp, block)
            np.testing.assert_allclose(got, exact, rtol=0, atol=1e-10)
            np.testing.assert_allclose(pred, loo, rtol=0, atol=1e-10)
            print(f"N={n} max leave-one-out error {np.max(np.abs(loo-pred)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--block", type=int, default=kernel.BLOCK, help="Tile width for the temporary factor")
    parser.add_argument("--verify", action="store_true", help="Read-only numerical, replay and interval checks")
    parser.add_argument("--self-test", action="store_true", help="Synthetic comparison with the dense solver")
    opts = vars(parser.parse_args())
    with threadpool_limits(limits=1):
        if opts.pop("self_test"):
            self_test()
        else:
            run(**opts)
