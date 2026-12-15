"""Scoring primitives shared by the data-preparation and verification scripts.

Conventions follow the authors' ensemble pipeline: quantiles are clipped to
[0, 1e6] and made monotone (running maximum) before scoring; WIS uses the 11
central intervals of the 23-quantile set plus the median (K = 11,
denominator K + 1/2); coverage is the central 95% interval (q025, q975).
"""
import numpy as np

from hub_io import LEV, QC

I = {round(float(l), 4): i for i, l in enumerate(LEV)}
W_UPPER = np.clip(2 * LEV - 1, 0, 1)          # ramp w(tau) = max(0, 2 tau - 1)


def wis_cov(Q, y):
    """Per-row WIS and 95% coverage for an (n, 23) quantile matrix."""
    Q = np.maximum.accumulate(np.clip(Q, 0, 1e6), axis=1)
    n = len(Q)
    w = np.zeros(n)
    pb = np.zeros(n)
    pa = np.zeros(n)
    K = 0
    for lo in LEV:
        if lo >= 0.5:
            break
        hi = round(1 - float(lo), 4)
        l = Q[:, I[round(float(lo), 4)]]
        u = Q[:, I[hi]]
        w += lo * (u - l)
        pb += np.where(y < l, l - y, 0.0)
        pa += np.where(y > u, y - u, 0.0)
        K += 1
    wis = (0.5 * np.abs(y - Q[:, 11]) + w + pb + pa) / (K + 0.5)
    cov = ((Q[:, I[0.025]] <= y) & (y <= Q[:, I[0.975]])).astype(float)
    return wis, cov


def focal_rule(Q, b56, ged0, ged1):
    """Leading-ED asymmetric upper-tail rule: shift quantiles by b56 * w(tau) on the log1p scale
    when ED log-growth is positive and non-decelerating and b56 > 0.
    Returns (shifted quantiles, trigger mask)."""
    on = np.isfinite(ged0) & np.isfinite(ged1) & (ged0 > 0) & (ged0 >= ged1) & (b56 > 0)
    Qt = np.where(on[:, None], np.expm1(np.log1p(Q) + b56[:, None] * W_UPPER[None, :]), Q)
    return Qt, on


def boot_ci(diff, clusters, B=5000, seed=1):
    """Cluster bootstrap CI of the mean of `diff` (ratio of cluster sums to cluster sizes)."""
    uc, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    c = np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(uc), size=(B, len(uc)))
    v = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
