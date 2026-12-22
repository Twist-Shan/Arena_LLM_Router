"""Exact average-budget optima on a finite prompt population, without a price grid."""
from dataclasses import dataclass
import numpy as np


def efficient(cost, score, order, convexify=True):
    keep = []
    for j in order:
        if keep and score[j] <= score[keep[-1]]:
            continue
        if keep and cost[j] == cost[keep[-1]]:
            keep.pop()
        while convexify and len(keep) > 1:
            a, b = keep[-2:]
            if ((score[b]-score[a]) * (cost[j]-cost[b]) >
                    (score[j]-score[b]) * (cost[b]-cost[a])):
                break
            keep.pop()
        keep.append(j)
    return keep


@dataclass
class Curve:
    x: np.ndarray
    y: np.ndarray
    start: np.ndarray
    steps: list
    n: int

    def value(self, budget):
        if np.any(np.asarray(budget) < self.x[0]-1e-12):
            raise ValueError('Below cheapest model')
        return np.interp(budget, self.x, self.y)

    def policy(self, b, m):
        # Sparse upgrades, split at most the final prompt across two models.
        k = np.searchsorted(self.x, b, side='right') - 1
        if k < 0:
            raise ValueError('Infeasible budget')
        ids = self.start.copy()
        for _, i, a, z in self.steps[:k]:
            assert ids[i] == a
            ids[i] = z
        weights = np.zeros((self.n, m))
        weights[np.arange(self.n), ids] = 1.
        if k < len(self.steps):
            _, i, a, z = self.steps[k]
            t = (b-self.x[k])/(self.x[k+1]-self.x[k])
            assert ids[i] == a
            weights[i, a], weights[i, z] = 1.-t, t
        return weights


def solve(cost, scores):
    n, m = scores.shape
    assert n > 0 and m == len(cost) and np.isfinite(scores).all() and np.isfinite(cost).all()
    order = np.argsort(cost, kind='stable').tolist()
    start, steps = [], []
    for i, row in enumerate(scores):
        hull = efficient(cost, row, order)
        start.append(hull[0])
        for a, z in zip(hull, hull[1:]):
            steps.append(((row[z]-row[a])/(cost[z]-cost[a]), i, a, z))
    steps.sort(key=lambda s: -s[0])  # stable on ties, preserving dependencies
    start = np.asarray(start)
    x = np.r_[cost[order[0]], cost[order[0]] + np.cumsum(
        [cost[z]-cost[a] for _, i, a, z in steps]) / n]
    y0 = scores[np.arange(n), start].mean()
    y = np.r_[y0, y0 + np.cumsum([scores[i,z]-scores[i,a] for _,i,a,z in steps])/n]
    assert (np.diff(x) > 0).all() and (np.diff(y) >= 0).all()
    assert abs(scores.max(axis=1).mean() - y[-1]) < 1e-11
    return Curve(x, y, start, steps, n)


class Comparison:
    def __init__(self, cost, scores):
        self.cost = cost
        self.scores = scores
        self.mu = scores.mean(axis=0)
        self.fixed = np.asarray(efficient(cost, self.mu, np.argsort(cost, kind='stable'), False))
        self.random = solve(cost, self.mu[None, :])
        self.personal = solve(cost, scores)
        # Use original costs at mixture knots to avoid floating-point errors on staircase jumps.
        self.random.x = cost[[self.random.start[0]] + [s[3] for s in self.random.steps]]
        self.knots = np.unique(np.r_[self.personal.x, self.random.x, cost[self.fixed]])
        self.peak = self.knots[np.argmax(self.personal.value(self.knots)-self.random.value(self.knots))]
        assert self.gap(self.knots).min() > -1e-10
        assert (self.random.value(self.knots)-self.mu[self.fixed_at(self.knots)]).min() > -1e-10

    def fixed_at(self, budget):
        k = np.searchsorted(self.cost[self.fixed], budget, side='right') - 1
        if np.any(k < 0):
            raise ValueError('Infeasible budget')
        return self.fixed[k]

    def gap(self, budget):
        return self.personal.value(budget) - self.random.value(budget)

    def policies(self, b):
        outputs = []
        for line, vals in [(self.random, self.mu[None, :]), (self.personal, self.scores)]:
            w = line.policy(b, len(self.cost))
            assert np.allclose(w.sum(axis=1), 1) and w.min() >= 0
            assert abs((w.mean(axis=0) @ self.cost) - min(b, line.x[-1])) < 1e-9
            assert abs((w * vals).sum()/len(vals) - line.value(b)) < 1e-10
            # Independently certify the global LP optimum by the shadow price dual bound.
            k = np.searchsorted(line.x, b, side='right') - 1
            lam = line.steps[k][0] if k < len(line.steps) else 0.
            bound = lam*b + (vals-lam*self.cost).max(axis=1).mean()
            assert abs(bound - line.value(b)) < 1e-10
            outputs.append(w)
        return outputs
