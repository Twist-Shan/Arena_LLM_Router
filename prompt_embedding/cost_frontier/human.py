"""Separate paired check on actual Arena menus. Both methods face the same menus."""
import csv
import json
import numpy as np
from scipy.special import expit
from inputs import ROOT, OUT, write_table

SEED = 8353
DRAWS = 3000
BUDGETS = np.array([2.5, 3., 4., 5., 6.])


class Menu:
    def __init__(self, advantage, low, delta, win, budgets):
        # All ballots with identical benefit/cost share the upgrade probability.
        ratio = advantage/delta
        self.k, self.g = np.unique(-ratio[ratio > 0], return_inverse=True)
        self.keep = ratio > 0
        self.low, self.win = low, win
        self.dx = delta[self.keep]
        self.budgets = budgets
        self.dy = (2*win-1.)[self.keep]

    def curve(self, weights, details=False):
        n = weights.sum()
        w = weights[self.keep]
        chunks = np.bincount(self.g, w*self.dx, minlength=len(self.k))
        correct = np.bincount(self.g, w*self.dy, minlength=len(self.k))
        base = np.dot(self.low, weights)/n
        left = self.budgets - base
        # Recompute both optimal allocations for each resampled prompt population.
        cost = np.r_[0., np.cumsum(chunks)]/n
        y = np.r_[0., np.cumsum(correct)]/n + 1. - np.dot(self.win, weights)/n
        if left.min() < 0 or (details and left.max() > cost[-1]):
            raise ValueError('Budgets must be feasible and bind in the original sample')
        # A bootstrap sample can saturate below the cap. Never force a negative-gain upgrade.
        acc = np.interp(left, cost, y)
        if not details:
            return acc
        q = np.zeros((len(left), len(weights)))
        q[:,self.keep] = np.clip((left[:,None] - cost[:-1])/(chunks/n), 0., 1.)[:,self.g]
        assert np.allclose(q[:,self.keep] @ self.dx / n, left)
        assert np.allclose((1.-self.win+q*(2*self.win-1)).mean(axis=1), acc)
        return acc, q


def run():
    p = ROOT/'local'
    with (OUT/'models.csv').open(encoding='utf8') as f:
        costs = {r['arena']:float(r['main']) for r in csv.DictReader(f)}
    with (p/'personalization/models.csv').open(encoding='utf-8-sig') as f:
        strengths = {r['model']:float(r['BT_strength']) for r in csv.DictReader(f)}
    dev = [json.loads(l) for l in (p/'private/votes.jsonl').open(encoding='utf-8') if '"dev"' in l]
    with np.load(p/'axis_scale/dev.npz') as f:
        np.testing.assert_array_equal(f['ids'].astype(str), [v['id'] for v in dev])
        logits = f['combined']
    y = np.array([v['y'] for v in dev])
    assert abs(np.mean(np.logaddexp(0,logits)-y*logits)-.6341957146285254) < 1e-10
    rows, ids, pairs = [], [], []
    for v, z in zip(dev, logits):
        a,b = v['a'], v['b']
        if a not in costs or b not in costs:
            continue
        l,h = sorted((a,b), key=costs.get)
        assert costs[h] > costs[l]
        ids.append(v['id'])
        pairs.append(l+'|'+h)
        rows.append([costs[l], costs[h]-costs[l], v['y'] if h==a else 1-v['y'],
                     strengths[h]-strengths[l], z if h==a else -z])
    low, delta, actual, bt, personal = np.array(rows).T
    assert len(low) == 2440
    # Only fitted log-odds and training cost proxies determine the decisions.
    base, router = [Menu(2*expit(z)-1, low, delta, actual, BUDGETS) for z in (bt,personal)]
    groups, group = np.unique(ids, return_inverse=True)
    _, pair = np.unique(pairs, return_inverse=True)
    ones = np.ones(len(low))
    u, q0 = base.curve(ones, True)
    v, q1 = router.curve(ones, True)
    # Permute the personalized choices only within the same pair, in expectation.
    # This preserves model frequencies exactly and costs even at the pair level.
    def shuffled(q):
        qbar = (np.bincount(pair, q)/np.bincount(pair))[pair]
        assert np.allclose(np.dot(qbar-q,delta), 0.)
        return np.mean(1.-actual+qbar*(2*actual-1))
    shuf = np.array([shuffled(q) for q in q1])
    # Score both menu policies under the same router before looking at their actual hits.
    pred = ((q1-q0)*(2*expit(personal)-1)).mean(axis=1)*100
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(DRAWS):
        weights = np.bincount(rng.integers(len(groups),size=len(groups)), minlength=len(groups))[group]
        diffs.append(router.curve(weights)-base.curve(weights))
    ci = np.quantile(diffs, [.025,.975], axis=0)*100
    result = []
    for k,b in enumerate(BUDGETS):
        result.append(dict(budget=b, votes=len(low), unique_prompts=len(groups),
            global_BT_correct=u[k], personalized_correct=v[k], gain_pp=(v[k]-u[k])*100,
            low_pp=ci[0,k], high_pp=ci[1,k], shuffle_within_pair_correct=shuf[k],
            vs_shuffle_pp=(v[k]-shuf[k])*100, self_predicted_pp=pred[k], seed=SEED, resamples=DRAWS))
        print(b, 'BT %.3f  personal %.3f  gap %.3f  [%.3f,%.3f] vs shuffle %.3f' %
              (100*u[k],100*v[k],100*(v[k]-u[k]),*ci[:,k],100*(v[k]-shuf[k])))
    print('pairs',len(set(pairs)), 'prompts',len(groups),'minimum',low.mean())
    write_table('human',result)


if __name__ == '__main__':
    run()
