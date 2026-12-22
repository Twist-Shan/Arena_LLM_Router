"""Independent LP checks on cost ties and all 3,610 prompts at a matched budget."""
import csv
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron
from inputs import ROOT, OUT
from frontier import Comparison


def optimum(c, y, b):
    n, m = y.shape
    result = linprog(-y.ravel(), A_ub=csr_matrix(np.tile(c, n)[None,:]), b_ub=[b*n],
                     A_eq=kron(eye(n), np.ones((1,m)), format='csr'), b_eq=np.ones(n),
                     method='highs-ipm', options={'time_limit': 60.})
    if not result.success:
        raise RuntimeError(result.message)
    return -result.fun/n


def run():
    rng = np.random.default_rng(4391)
    for _ in range(10):
        # Include price ties, dominated alternatives and equal marginal rewards.
        c = rng.integers(1, 6, 9)
        scores = rng.integers(0, 9, (11,9))/8
        a = Comparison(c,scores)
        for b in [min(c), min(c)*.65+max(c)*.35, max(c)]:
            a.policies(b)
            assert abs(optimum(c,scores,b)-a.personal.value(b)) < 1e-9
            assert abs(optimum(c,scores.mean(axis=0)[None,:],b)-a.random.value(b)) < 1e-9
    with (OUT/'models.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT/'local/axis_scale/mean_win.npz') as d:
        scores = d['combined'][:,[d['models'].tolist().index(r['arena']) for r in rows]]
    for mode in ['main','uniform','stress']:
        cost = np.array([float(row[mode]) for row in rows])
        with (OUT/(mode+'_budgets.csv')).open(encoding='utf8') as f:
            row = next(row for row in csv.DictReader(f) if float(row['budget']) == 5)
        for method, matrix in [('randomized',scores.mean(axis=0)[None,:]),('personalized',scores)]:
            val = optimum(cost,matrix,5.)
            err = abs(val-float(row[method+'_win']))
            print(mode, method, 'LP check at $5', val, 'absolute error', err, flush=True)
            assert err < 1e-8
    print('All checks passed.')


if __name__ == '__main__':
    run()
