"""Reconstruct §4 predictions and the worked example from saved weights. No training."""
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'logloss_pilot'))
import fit


def check():
    _, a, b, y, _, _, _, folds, _, _ = fit.load_data()
    with (np.load(ROOT / 'local/discrimination/base_-1.npz') as base,
          np.load(ROOT / 'local/axis_scale/model.npz') as model,
          np.load(ROOT / 'local/axis_scale/dev.npz') as ref):
        ix = base['ix']
        np.testing.assert_array_equal(ix, np.flatnonzero(folds == -1))
        assert len(ix) == 3808 and np.all(model['sd'] > 0)
        raw, z = base['current'], base['need']
        x = np.column_stack([np.ones(len(ix)), (z - model['mu']) / model['sd']])
        eta = x @ model['scalar']
        overall = 2 * expit(eta)
        gates = 2 * expit(x @ model['combined'])
        coef = base['current_coef'][:, -10:] / base['need_scale']
        contributions = z * (coef[a[ix]] - coef[b[ix]])
        changes = (gates - 1) * contributions
        calibrated = raw * overall
        final = overall * (raw + changes.sum(axis=1))
        for name, score, target in [('raw', raw, .634876), ('scalar', calibrated, .634435),
                                     ('combined', final, .634196)]:
            np.testing.assert_allclose(score, ref[name], rtol=0, atol=1e-10)
            nll = np.logaddexp(0, (1 - 2 * y[ix]) * score).mean()
            assert round(nll, 6) == target
            print(name, len(ix), 'tickets, mean log-loss', nll)
        switched = np.flatnonzero((calibrated > 0) != (final > 0))
        assert len(switched) == 55 and ((final[switched] > 0) == y[ix[switched]]).sum() == 28
        row = switched[0]
        k = np.argmax(np.abs(changes[row]))
        assert row == 7 and model['axes'][k] == 'C'
        observed = [z[row,k], x[row,k+1], eta[row], overall[row], gates[row,k],
                    contributions[row,k], changes[row,k], changes[row].sum(),
                    raw[row], calibrated[row], final[row]]
        np.testing.assert_allclose(observed, [.3575834, 1.5005752, -.3722650, .8159877, .7112455,
                                              -.0625739, .0180685, .0232234,
                                              -.0054797, -.0044713, .0144787], atol=1e-7,rtol=0)
        print('First change, one-based development row', row+1, 'axis', model['axes'][k])
        print('raw, standardized, eta, overall, axis, contribution, correction, sum, logits')
        print(np.round(observed, 7))
        print('probabilities', expit(observed[-3:]))


if __name__ == '__main__':
    check()
