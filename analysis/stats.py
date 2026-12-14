"""Vectorised bootstrap correlation utilities."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _corr_rows(X, Y):
    X = X - X.mean(-1, keepdims=True)
    Y = Y - Y.mean(-1, keepdims=True)
    return (X * Y).sum(-1) / np.sqrt((X * X).sum(-1) * (Y * Y).sum(-1))


def corr(x, y, method="pearson"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    if method == "spearman":
        x, y = rankdata(x), rankdata(y)
    return float(_corr_rows(x[None], y[None])[0])


def boot_corr(x, y, method="pearson", n_boot=1000, seed=0, ci=95):
    """Point estimate and percentile bootstrap CI (resampling items)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    X, Y = x[idx], y[idx]
    if method == "spearman":
        X, Y = rankdata(X, axis=1), rankdata(Y, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rs = _corr_rows(X, Y)
    lo, hi = np.nanpercentile(rs, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return corr(x, y, method), float(lo), float(hi)


def boot_corr_diff(x1, x2, y, method="pearson", n_boot=2000, seed=0):
    """Paired bootstrap of r(x1, y) - r(x2, y). Returns (diff, lo, hi, p_two_sided)."""
    x1, x2, y = (np.asarray(a, float) for a in (x1, x2, y))
    ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(y)
    x1, x2, y = x1[ok], x2[ok], y[ok]
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    A, B, Y = x1[idx], x2[idx], y[idx]
    if method == "spearman":
        A, B, Y = (rankdata(M, axis=1) for M in (A, B, Y))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = _corr_rows(A, Y) - _corr_rows(B, Y)
    point = corr(x1, y, method) - corr(x2, y, method)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    p = 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))
    return float(point), float(lo), float(hi), float(min(p, 1.0))


def partial_corr(x, y, Z):
    """Pearson partial correlation of x and y controlling for columns of Z (linear)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x)), np.asarray(Z, float)])
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    x, y, Z = x[ok], y[ok], Z[ok]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return corr(rx, ry)


def within_group_corr(x, y, groups, method="pearson"):
    """Correlation after removing group means from x and y (pooled within-group correlation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.asarray(groups)
    xd, yd = x.copy(), y.copy()
    for k in np.unique(g):
        s = g == k
        xd[s] -= np.nanmean(x[s])
        yd[s] -= np.nanmean(y[s])
    return corr(xd, yd, method)
