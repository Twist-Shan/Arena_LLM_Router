"""Recount decisive Arena votes and reconstruct the two $5 estimates, without refitting."""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "local"
OPE = DATA / "ope"
ASSIGN = DATA / "assignment"


def check():
    names = json.loads((OPE / "cohort.json").read_text(encoding="utf8"))["models"]
    r1 = names.index("deepseek-r1-0528")
    pro = names.index("gemini-2.5-pro")
    opponents = len(names) - 1
    assert opponents == 24
    with (ASSIGN / "allocation.csv").open(encoding="utf-8-sig") as src:
        budget = [row for row in csv.DictReader(src) if float(row["budget"]) == 5]
    assert len(budget) == 5
    with np.load(ASSIGN / "contributions.npz") as saved:
        idx, = np.flatnonzero(saved["grid"] == 5)
        ref = {key: saved[key][idx, :2] for key in ("ips", "dr")}

    counts = np.zeros(5, dtype=int)
    pieces = []
    groups = []
    for row in sorted(budget, key=lambda x: int(x["fold"])):
        k = int(row["fold"])
        assert (row["base"], row["upgrade"]) == (names[r1], names[pro])
        with np.load(OPE / f"fold_{k}.npz") as z:
            a, b, y, g = (z[key] for key in ("a", "b", "y", "g"))
            assert np.all((y == 0) | (y == 1)) and np.all(a != b)
            winner = np.where(y == 1, a, b)
            plays = (a == pro) | (b == pro)
            direct = plays & ((a == r1) | (b == r1))
            counts += [len(a), plays.sum(), (winner == pro).sum(), direct.sum(),
                       (direct & (winner == pro)).sum()]

            groups.extend(z["group_ids"].tolist())
            with np.load(ASSIGN / f"ten_{k}.npz") as fitted:
                np.testing.assert_array_equal(fitted["group_ids"], z["group_ids"])
                delta = fitted["score"][:, pro] - fitted["score"][:, r1]
            n = len(delta)
            q = float(row["upgrade_fraction"])
            assert 0 < q < 1 and int(row["n"]) == n
            cutoff = np.sort(-delta)[int(q * n)]
            assignment = (-delta < cutoff).astype(float)
            tied = -delta == cutoff
            assignment[tied] = (q*n - assignment.sum()) / tied.sum()
            assert np.isclose(assignment.mean(), q)
            # Each prompt has total weight 1, even when voted on multiple times.
            weight = 1 / np.bincount(g)[g]
            np.testing.assert_allclose(weight, z["weight"])
            assert (z["e_context"] > 0).all()
            factor = 1 / (opponents * z["e_context"])
            fold = []
            for prob in [np.full(n, q), assignment]:
                contributions = np.zeros((3, n))
                for m, pi in [(pro, prob[g]), (r1, 1-prob[g])]:
                    present = (a == m) | (b == m)
                    win = winner == m
                    predicted = np.where(a == m, z["r_plain"], 1-z["r_plain"])
                    values = (z["v_plain"][:, m], factor*present*(win-predicted), factor*win)
                    for i, val in enumerate(values):
                        contributions[i] += np.bincount(g, weights=weight*pi*val, minlength=n)
                fold.append(contributions)
            pieces.append(np.array(fold))
    assert counts.tolist() == [9362, 1254, 905, 46, 29]
    assert len(groups) == len(set(groups)) == 9200
    base, correction, ips = np.concatenate(pieces, axis=-1).transpose(1, 0, 2)
    dr = base + correction
    np.testing.assert_allclose(ips, ref["ips"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(dr, ref["dr"], atol=1e-10, rtol=0)
    print("Pro vs R1: 29/46 = {:.2%}, pool: 905/1254 = {:.2%}".format(29/46, 905/1254))
    for i, label in enumerate(("random", "ten")):
        print(f"{label}: {base[i].mean():.2%} {correction[i].mean()*100:+.2f} pp"
              f" = {dr[i].mean():.2%} DR, {ips[i].mean():.2%} IPS")
    print(f"DR gain: {(dr[1]-dr[0]).mean()*100:+.2f} pp")
    print("Matched both estimators on all 9,200 prompts.")


if __name__ == "__main__":
    check()
