"""Exact blocked kernel ridge with a free intercept and prompt-wise leave-one-out.

All factors are float64. Only the lower triangle of the block grid is stored,
in a local temporary mapping. The inverse triangular factor replaces L in the
same storage. No square prediction matrix or full symmetric inverse is formed.
"""
from collections import defaultdict
import mmap
from tempfile import TemporaryFile
import time

import numpy as np
from scipy.linalg import blas, cho_factor, cho_solve, lapack

BLOCK = 1536
MISSING_BATCH = 512


def predict(x, anchor, alpha):
    pred = np.empty((len(x), alpha.shape[1]))
    for start in range(0, len(x), 256):
        part = slice(start, start+256)
        sim = x[part] @ anchor.T
        sim *= .5*(1. + sim)
        pred[part] = sim @ alpha[:-1] + alpha[-1]
    return pred


def _factor(anchor, parts, backing):
    grid = []
    offset = 0
    for i, ri in enumerate(parts):
        row = []
        for j, rj in enumerate(parts[:i+1]):
            shape = (ri.stop-ri.start, rj.stop-rj.start)
            c = np.ndarray(shape, dtype=np.float64, buffer=backing, offset=offset, order="F")
            offset += c.nbytes
            np.matmul(anchor[ri], anchor[rj].T, out=c)
            c *= .5*(1. + c)
            if i == j:
                c.flat[::len(c)+1] += 1.
                for prev in row:
                    c[:] = blas.dsyrk(-1., prev, beta=1., c=c, lower=1, overwrite_c=1)
                factor, info = lapack.dpotrf(c, lower=1, clean=1, overwrite_a=1)
                if info:
                    raise ArithmeticError(f"Kernel Cholesky failed in block {i} ({info})")
                c[:] = factor
            else:
                for k in range(j):
                    c[:] = blas.dgemm(-1., row[k], grid[j][k], beta=1., c=c, trans_b=1, overwrite_c=1)
                c[:] = blas.dtrsm(1., grid[j][j], c, side=1, lower=1, trans_a=1, overwrite_b=1)
            row.append(c)
        grid.append(row)
    assert offset == len(backing)
    return grid


def _solve(grid, parts, rhs):
    """Solve L L' x = rhs before overwriting L."""
    rows = [np.array(rhs[p], order="F", copy=True) for p in parts]
    for i, c in enumerate(rows):
        for k in range(i):
            c[:] = blas.dgemm(-1., grid[i][k], rows[k], beta=1., c=c, overwrite_c=1)
        c[:] = blas.dtrsm(1., grid[i][i], c, lower=1, overwrite_b=1)
    for i in reversed(range(len(rows))):
        c = rows[i]
        for k in range(i+1, len(rows)):
            c[:] = blas.dgemm(-1., grid[k][i], rows[k], trans_a=1, beta=1., c=c, overwrite_c=1)
        c[:] = blas.dtrsm(1., grid[i][i], c, lower=1, trans_a=1, overwrite_b=1)
    return np.vstack(rows)


def _invert(grid, parts):
    """In-place block inversion of lower L. diag((LL')^-1) = column norms squared."""
    diag = np.empty(parts[-1].stop)
    for j in reversed(range(len(parts))):
        # For L = [[D, 0], [C, T]], the lower-left block of its inverse
        # is -T^-1 C D^-1. Traverse C bottom-up so unsolved rows remain intact.
        for i in reversed(range(j+1, len(parts))):
            c = grid[i][j]
            c[:] = blas.dtrmm(1., grid[i][i], c, lower=1, overwrite_b=1)
            for k in range(j+1, i):
                c[:] = blas.dgemm(1., grid[i][k], grid[k][j], beta=1., c=c, overwrite_c=1)
            c[:] = blas.dtrsm(-1., grid[j][j], c, side=1, lower=1, overwrite_b=1)
        d, info = lapack.dtrtri(grid[j][j], lower=1, overwrite_c=1)
        if info:
            raise ArithmeticError(f"Triangular inversion failed in block {j} ({info})")
        grid[j][j][:] = d
        diag[parts[j]] = sum(np.einsum("ij,ij->j", row[j], row[j]) for row in grid[j:])
    return diag


def _columns(grid, parts, chosen):
    """Selected columns of A = inv(L)' inv(L) from the blocked triangular inverse."""
    result = [np.zeros((p.stop-p.start, len(chosen)), order="F") for p in parts]
    for i, row in enumerate(grid):
        width = np.searchsorted(chosen, parts[i].stop)
        if not width:
            continue
        selected = np.empty((parts[i].stop-parts[i].start, width), order="F")
        for j, x in enumerate(row):
            p = parts[j]
            lo, hi = np.searchsorted(chosen, (p.start, p.stop))
            if hi > lo:
                selected[:, lo:hi] = x[:, chosen[lo:hi]-p.start]
        for j, x in enumerate(row):
            c = result[j][:, :width]
            c[:] = blas.dgemm(1., x, selected, trans_a=1, beta=1., c=c, overwrite_c=1)
    return np.vstack(result)


def _missing_batches(target):
    groups = defaultdict(list)
    for j in range(target.shape[1]):
        miss = tuple(np.flatnonzero(np.isnan(target[:, j])))
        if miss:
            groups[miss].append(j)
    union, batch = set(), []
    for miss, cols in groups.items():
        if len(union.union(miss)) > MISSING_BATCH:
            yield np.array(sorted(union)), batch
            union, batch = set(), []
        union.update(miss)
        batch.append((np.array(miss), cols))
    if batch:
        yield np.array(sorted(union)), batch


def _single(anchor, target, parts, backing, start):
    n, width = target.shape
    grid = _factor(anchor, parts, backing)
    print(f"  Cholesky {n} in {time.monotonic()-start:.1f}s", flush=True)
    # Independent solves for selected unit vectors check the inverse diagonal.
    checks = np.unique(np.r_[np.linspace(0, n-1, min(32, n), dtype=int),
                             [p.start for p in parts], [p.stop-1 for p in parts]])
    rhs = np.zeros((n, 1+width+len(checks)))
    rhs[:, 0] = 1.
    rhs[:, 1:1+width] = np.nan_to_num(target)
    rhs[checks, 1+width+np.arange(len(checks))] = 1.
    sol = _solve(grid, parts, rhs)
    diag = _invert(grid, parts)
    direct = sol[checks, 1+width+np.arange(len(checks))]
    np.testing.assert_allclose(diag[checks], direct, rtol=0, atol=1e-10)
    print(f"  Inverse diagonal in {time.monotonic()-start:.1f}s", flush=True)
    # B = A - vv'/s is the inverse with an unpenalized intercept.
    v = sol[:, 0]
    s = v.sum()
    d = diag - v*v/s
    assert s > 0 and d.min() > 0
    b = v @ rhs[:, 1:1+width] / s
    alpha = sol[:, 1:1+width] - np.outer(v, b)
    loo = target - alpha/d[:, None]
    for union, groups in _missing_batches(target):
        a = _columns(grid, parts, union)
        np.testing.assert_allclose(a[union, np.arange(len(union))], diag[union], rtol=0, atol=1e-10)
        for miss, cols in groups:
            # Delete M by the Schur complement B - B[:,M] inv(B[M,M]) B[M,:].
            cross = a[:, np.searchsorted(union, miss)] - np.outer(v/s, v[miss])
            factor = cho_factor(cross[miss], lower=True)
            deleted = np.ix_(miss, cols)
            correction = cho_solve(factor, alpha[deleted])
            alpha[:, cols] -= cross @ correction
            b[cols] -= v[miss] @ correction / s
            np.testing.assert_allclose(alpha[deleted], 0., atol=1e-10, rtol=0)
            alpha[deleted] = 0.
            adjusted = d - np.einsum("ij,ji->i", cross, cho_solve(factor, cross.T))
            keep = np.ones(n, dtype=bool)
            keep[miss] = False
            assert adjusted[keep].min() > 0
            obs = np.ix_(keep, cols)
            loo[obs] = target[obs] - alpha[obs]/adjusted[keep, None]
            loo[deleted] = -correction
    check = dict(anchors=n, diagonal_checks=len(checks),
                 max_diagonal_error=float(np.max(np.abs(diag[checks]-direct))),
                 temporary_bytes=len(backing))
    return np.vstack([alpha, b]), loo, check


def residuals(anchor, target, alpha, loo):
    """Check every observed KRR equation, intercept condition, and unobserved prediction."""
    fitted = predict(anchor, anchor, alpha)
    known = np.isfinite(target)
    errors = dict(normal_equations=float(np.max(np.abs((fitted + alpha[:-1] - target)[known]))),
                  intercept=float(np.max(np.abs(alpha[:-1].sum(0)))),
                  missing_prediction=float(np.max(np.abs((fitted-loo)[~known]), initial=0.)))
    assert np.isfinite(loo).all() and np.all(alpha[:-1][~known] == 0)
    if not all(v < 1e-8 for v in errors.values()):
        raise ArithmeticError(f"Kernel residual check failed: {errors}")
    return errors


def coefficients(anchor, target, directory, block=BLOCK):
    """Bound temporary storage even when many labels are missing on one axis."""
    n, width = target.shape
    if block < 1 or len(anchor) != n or np.isfinite(target).sum(0).min() < 2:
        raise ValueError("Invalid block size, anchors, or insufficient observations")
    groups = defaultdict(list)
    for j in range(width):
        miss = tuple(np.flatnonzero(np.isnan(target[:, j])))
        groups[miss if len(miss) > MISSING_BATCH else ()].append(j)
    alpha = np.zeros((n+1, width))
    loo = np.empty_like(target, dtype=float)
    diagnostics = []
    for drop, cols in groups.items():
        use = np.ones(n, dtype=bool)
        use[list(drop)] = False
        x = anchor[use] if drop else anchor
        parts = [slice(i, min(i+block, len(x))) for i in range(0, len(x), block)]
        size = 8 * sum((p.stop-p.start)*p.stop for p in parts)
        print(f"  {len(x)} anchors, {len(cols)} outputs, {size/1e9:.3f} GB mapped", flush=True)
        with TemporaryFile(dir=directory) as stream:
            stream.truncate(size)
            with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE) as backing:
                coef, pred, check = _single(x, target[np.ix_(use, cols)], parts, backing, time.monotonic())
        alpha[np.ix_(use.tolist()+[True], cols)] = coef
        loo[np.ix_(use, cols)] = pred
        if drop:
            loo[np.ix_(~use, cols)] = predict(anchor[~use], x, coef)
        diagnostics.append(check)
    errors = residuals(anchor, target, alpha, loo)
    return alpha, loo, dict(factors=diagnostics, residuals=errors)
