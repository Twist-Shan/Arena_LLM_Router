"""Compare 200-prompt rating strategies with the frozen Arena shared model.

Train on 31,456 votes for every configuration. Scores are averaged *before*
the kernel fit. Comparators ending in '_avg' instead take the arithmetic
mean of per-vote losses over independent fits. No logits are averaged.
"""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "coverage_full"))
from common import AXES, arguments, fit, dump, sha, read, reference, normalized
from infer import predict
from nonlinear import gate_features

OUT = ROOT / "local" / "panel200"
REF = fit.OUT / "semantic_gap_weights.npz"
RIDGE = 500.
WIDTH = len(AXES)


def panels(panel, rows, old):
    """Map anonymous labels to *training* prompt keys and intersect all complete sets."""
    ids = panel["ids"].astype(str)
    models = panel["models"].astype(str).tolist()
    values = np.asarray(panel["scores"], dtype=float)
    assert "".join(panel["axes"].astype(str).ravel()) == AXES
    assert ids.shape == (200,) and len(set(ids)) == 200
    assert len(models) == len(set(models)) > 0
    assert values.ndim == 4 and values.shape[1] > 0
    assert values.shape == (len(models), values.shape[1], len(ids), WIDTH)
    assert (np.isnan(values) | ((values >= 0) & (values <= 4))).all()
    byid = {r["id"]: i for i, r in enumerate(rows[:5000]) if r["part"] == "train"}
    assert set(ids).issubset(byid)
    indices = np.array([byid[k] for k in ids])
    prior = old[indices]  # Already scaled to [0,1] in coverage_full.
    complete = np.isfinite(values).all((0, 1, 3)) & np.isfinite(prior).all(1)
    if complete.sum() < 2:
        raise ValueError("Need at least two complete training prompts in common.")
    keys = [rows[j]["key"] for j in indices[complete]]
    scaled = values[:, :, complete, :] / 4.
    sizes = range(1, len(models)+1)
    passes = range(1, scaled.shape[1]+1)
    targets = {f"m{i}_r{j}": scaled[i-1, j-1] for i in sizes for j in passes}
    targets.update({f"m{i}_mean": scaled[i-1].mean(0) for i in sizes})
    targets.update({f"r{j}_mean": scaled[:, j-1].mean(0) for j in passes})
    targets.update(all_mean=scaled.mean((0, 1)), old=prior[complete])
    groups = {
        "single_avg": [f"m{i}_r{j}" for i in sizes for j in passes],
        "within_avg": [f"m{i}_mean" for i in sizes],
        "across_avg": [f"r{j}_mean" for j in passes],
    }
    groups.update({f"m{i}_single_avg": [f"m{i}_r{j}" for j in passes] for i in sizes})
    groups.update({f"r{j}_single_avg": [f"m{i}_r{j}" for i in sizes] for j in passes})
    meta = dict(models={f"m{i}": models[i-1] for i in sizes}, rounds=len(passes),
                axes=AXES, sampled=len(ids), complete=len(keys), excluded=ids[~complete].tolist(),
                missing_old=int((~np.isfinite(prior).all(1)).sum()),
                missing_new=int((~np.isfinite(values).all((0, 1, 3))).sum()),
                loss_averages=groups)
    return keys, targets, meta


def shared_design(data, train):
    """Prepare the same scaled pair design and penalties as proxy.tune('shared') once."""
    ids, a, b, y, tags, x, shape = data[:7]
    with np.load(REF) as f:
        assert str(f["selected"]) == "medium"
        state = {k: f[k] for k in f.files if k.endswith(("_mean", "_scale"))}
        state.update(strength=f["strength"], shared_coef=f["medium_main"],
                     shared_gate=f["medium_shared"])
    s = state["strength"]
    blocks = {}
    for k, v in zip(("tags", "text", "shape"), (tags, x, shape)):
        blocks[k] = (v-state[k+"_mean"])/state[k+"_scale"]
    gap = s[a]-s[b]
    linear, poly, params = gate_features(blocks, train, gap)
    for k, v in params.items():
        np.testing.assert_allclose(v, state[k], atol=1.e-10, rtol=0)
    J = np.column_stack((linear, poly, blocks["text"]*gap[:, None]))
    # The extra columns occupy the last WIDTH positions in each signed candidate block.
    blocks["extra"] = np.zeros((len(ids), WIDTH))
    matrix, diag, width = fit.design(tuple(blocks), blocks, a, b, train)
    val, _, _ = fit.design(tuple(blocks), blocks, a, b, ~train)
    M = len(s)
    freq = np.bincount(np.r_[a[train], b[train]], minlength=M)
    for design, mask in ((matrix, train), (val, ~train)):
        coords = design.indices.reshape(mask.sum(), 2, width)
        np.testing.assert_array_equal(coords[:, :, -1], (np.c_[a[mask], b[mask]]+1)*width-1)
    portion = np.r_[1., np.full(tags.shape[1]+x.shape[1], 300.),
                    np.full(shape.shape[1], 500.), np.full(WIDTH, RIDGE)]
    penalty = np.r_[np.tile(portion, M), np.full(linear.shape[1], 250.),
                    np.full(poly.shape[1], 1500.), np.full(x.shape[1], 300.)]
    del linear, poly, blocks
    Jt, Jv = J[train], J[~train]
    diagonal = np.r_[diag, .25*(Jt*Jt).sum(0)]
    main = M*width
    start = np.zeros_like(diagonal)
    start[:main:width] = s
    observed = y[train]

    def solve(raw):
        if np.all(raw[train].std(0) <= 1.e-9):
            # A constant rater provides no useful feature. Preserve this case in comparisons.
            mu, scale, keep = raw[train].mean(0), np.ones(WIDTH), np.zeros(WIDTH, bool)
            z = np.zeros_like(raw)
        else:
            z, mu, scale, keep = normalized(raw, train)
        for mat, mask in ((matrix, train), (val, ~train)):
            values = mat.data.reshape(mask.sum(), 2, width)
            values[:, 0, -WIDTH:] = z[mask]
            values[:, 1, -WIDTH:] = -z[mask]
        diagonal[:main].reshape(M, width)[:, -WIDTH:] = np.outer(freq, .25*(z[train]**2).mean(0))
        conditioning = (penalty+diagonal)**(-.5)

        def objective(c):
            w = c*conditioning
            logits = matrix@w[:main]+Jt@w[main:]
            error = fit.expit(logits)-observed
            value = fit.nll(observed, logits).sum()+.5*w@(penalty*w)
            grad = np.r_[matrix.T@error, Jt.T@error]+penalty*w
            return value, grad*conditioning

        res = fit.minimize(objective, start/conditioning, jac=True, method="L-BFGS-B",
                           options=dict(maxiter=350, ftol=1.e-11, gtol=1.e-7))
        if not res.success:
            raise RuntimeError(res.message)
        weight = res.x*conditioning
        logits = val@weight[:main]+Jv@weight[main:]
        return logits, dict(mu=mu, scale=scale, keep=keep, coef=weight[:main].reshape(M, width),
                            gate=weight[main:])
    return state, solve


def train_models(data, keys, targets):
    ids, a, b, y, tags, x, shape, folds = data[:8]
    train = folds >= 0
    assert train.sum() == 31456 and (~train).sum() == 3808 and len(set(ids[~train])) == 3610
    assert set(keys) <= set(ids[train]) and set(keys).isdisjoint(ids[~train])
    preds = {"shared": reference(data, ~train)}
    # The joint solve shares only the kernel. Each output gets independent coefficients
    # and leave-one-anchor-out predictions on its own training examples.
    stacked = np.column_stack(list(targets.values()))
    raw, kernel = predict(ids, x, train, dict(zip(keys, stacked)))
    weights, solve = shared_design(data, train)
    weights.update(anchor=kernel["anchor"], anchor_id=kernel["anchor_id"])
    seen = {}
    t = time.perf_counter()
    for j, (key, ratings) in enumerate(targets.items()):
        sl = slice(j*WIDTH, (j+1)*WIDTH)
        token = ratings.tobytes()
        if token not in seen:
            seen[token] = solve(raw[:, sl])
        pred, state = seen[token]
        preds[key] = pred
        weights[key+"_alpha"] = kernel["alpha"][:, sl]
        weights.update({key+"_"+k: v for k, v in state.items()})
        print(f"{j+1}/{len(targets)} {key} {time.perf_counter()-t:.1f}s", flush=True)
    return preds, weights


def statistics(data, preds, meta):
    ids, _, _, y = data[:4]
    dev = data[7] < 0
    ids, y = ids[dev], y[dev]
    loss = {k: fit.nll(y, v) for k, v in preds.items()}
    for name, members in meta["loss_averages"].items():
        loss[name] = np.mean([loss[k] for k in members], axis=0)
    primary = ("all_mean", "single_avg")
    pairs = [primary, ("within_avg", "single_avg"), ("across_avg", "single_avg"),
             ("all_mean", "within_avg"), ("all_mean", "across_avg"), ("across_avg", "within_avg")]
    pairs.extend((k, ref) for k in loss for ref in ("shared", "old", "single_avg") if k != ref)
    pairs.extend(("all_mean", k) for k in preds)
    for k in meta["models"]:
        pairs.extend([(k+"_mean", k+"_single_avg"), (k+"_mean", k+"_r1")])
    for j in range(1, meta["rounds"]+1):
        pairs.append((f"r{j}_mean", f"r{j}_single_avg"))
    pairs = list(dict.fromkeys(pairs))
    diff = np.column_stack([loss[k]-loss[ref] for k, ref in pairs])
    assert np.isfinite(diff).all()
    ci = fit.paired_intervals(ids, diff)
    deltas = {k+" minus "+ref: {"delta": float(diff[:, j].mean()), "ci": ci[:, j].tolist()}
              for j, (k, ref) in enumerate(pairs)}
    _, group = np.unique(ids, return_inverse=True)
    count = np.bincount(group)
    return dict(**meta, train_votes=int((~dev).sum()), dev_votes=len(ids), dev_prompts=len(count),
                ridge=RIDGE, bootstrap_seed=5741, bootstrap_draws=fit.BOOT,
                bootstrap_unit="development prompt, fixed fits, 95% percentile intervals",
                estimand="Per-vote natural-log loss. _mean averages ratings before training. "
                         "_avg averages independent per-vote losses after training.",
                primary=" minus ".join(primary),
                loss={k: float(v.mean()) for k, v in loss.items()},
                prompt_equal={k: float((np.bincount(group, weights=v)/count).mean()) for k, v in loss.items()},
                deltas=deltas)


def replay(data, keys, weights, preds, report):
    """Reconstruct all utilities from saved transforms, kernel and downstream weights."""
    ids, a, b, y, tags, x, shape, folds = data[:8]
    dev = folds < 0
    np.testing.assert_array_equal(preds["dev_id"], ids[dev].astype("S64"))
    assert set(weights["anchor_id"].astype(str)) == set(keys)
    base = [(v[dev]-weights[k+"_mean"])/weights[k+"_scale"]
            for k, v in (("tags", tags), ("text", x), ("shape", shape))]
    Z = np.column_stack([np.ones(dev.sum()), *base])
    narrow = np.clip(np.column_stack([base[0], base[2]]), -3, 3)
    i, j = np.triu_indices(narrow.shape[1])
    gate = np.column_stack([(narrow-weights["linear_mean"])/weights["linear_scale"],
                            (narrow[:, i]*narrow[:, j]-weights["poly_mean"])/weights["poly_scale"],
                            base[1]])
    sim = x[dev]@weights["anchor"].T
    kernel = np.column_stack([.5*(sim+sim*sim), np.ones(dev.sum())])
    idx = np.arange(dev.sum())
    for k in set(report["loss"])-set(report["loss_averages"]):
        if k == "shared":
            design = Z
        else:
            proxy = np.clip(kernel@weights[k+"_alpha"], 0., 1.)
            z = (proxy-weights[k+"_mu"])/weights[k+"_scale"]
            z[:, ~weights[k+"_keep"]] = 0.
            design = np.column_stack([Z, z])
        scores = design@weights[k+"_coef"].T + np.outer(gate@weights[k+"_gate"], weights["strength"])
        logits = scores[idx, a[dev]]-scores[idx, b[dev]]
        np.testing.assert_allclose(logits, preds[k], rtol=0, atol=1.e-9)
        nll = -np.log(fit.expit((2*y[dev]-1)*logits)).mean()
        np.testing.assert_allclose(nll, report["loss"][k], atol=1.e-10, rtol=0)
    for label, members in report["loss_averages"].items():
        np.testing.assert_allclose(report["loss"][label], np.mean([report["loss"][k] for k in members]))
    for label, row in report["deltas"].items():
        left, right = label.split(" minus ")
        np.testing.assert_allclose(report["loss"][left]-report["loss"][right], row["delta"], atol=1.e-12)


def main(verify=False):
    data, _, rows, reps = arguments()
    source = OUT/"panel.npz"
    digest = sha(source)
    with np.load(source, allow_pickle=False) as panel:
        keys, targets, meta = panels(panel, rows, reps["N"])
    print("Common complete training prompts", len(keys), flush=True)
    if not verify:
        preds, weights = train_models(data, keys, targets)
        result = statistics(data, preds, meta)
        result.update(panel_sha256=digest, reference_sha256=sha(REF))
        assert sha(source) == digest
        np.savez(OUT/"loss_weights.npz", **weights)
        np.savez(OUT/"loss_predictions.npz", dev_id=data[0][data[7] < 0].astype("S64"), **preds)
        dump(OUT/"loss.json", result)
        with (OUT/"loss.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.writer(stream)
            refs = ["shared", "old", "single_avg"]
            w.writerow(["name", "loss", "prompt_equal"] +
                       [ref+"_"+s for ref in refs for s in ("delta", "low", "high")])
            for k, v in result["loss"].items():
                row = [k, v, result["prompt_equal"][k]]
                for ref in refs:
                    item = result["deltas"].get(k+" minus "+ref)
                    row.extend([item["delta"], *item["ci"]] if item else [0., 0., 0.])
                w.writerow(row)
    report = read(OUT/"loss.json")
    assert report["panel_sha256"] == digest and report["reference_sha256"] == sha(REF)
    with np.load(OUT/"loss_weights.npz") as weights, np.load(OUT/"loss_predictions.npz") as preds:
        replay(data, keys, weights, preds, report)
    print("Verified", report["primary"], report["deltas"][report["primary"]], flush=True)
    print(report["loss"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="replay saved weights without fitting")
    with threadpool_limits(limits=1):
        main(parser.parse_args().verify)
