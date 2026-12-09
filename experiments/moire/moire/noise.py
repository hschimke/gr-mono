"""Poisson-Gaussian noise model, estimated from the mosaic itself:
var(v) = a + b*max(v, 0) in normalised raw units."""
from __future__ import annotations

import numpy as np

from .cfa import Cfa


def estimate_noise(cfa: Cfa, bins: int = 16) -> tuple[float, float]:
    """Robust fit of (a, b) from same-colour second differences. Texture
    inflates the estimate a little; the lower half of each bin is used."""
    levels, variances = [], []
    for r in (0, 1):
        for c in (0, 1):
            p = cfa.v[r::2, c::2]
            ok = ~(cfa.clipped[r::2, c::2])
            res = p[:, 1:-1] - (p[:, :-2] + p[:, 2:]) / 2
            lvl = p[:, 1:-1]
            m = ok[:, 1:-1] & ok[:, :-2] & ok[:, 2:]
            levels.append(lvl[m])
            variances.append(res[m] ** 2 / 1.5)
    lvl = np.concatenate(levels)
    var = np.concatenate(variances)
    if lvl.size < 100:
        return 1e-8, 0.0
    edges = np.quantile(lvl, np.linspace(0, 1, bins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lvl >= lo) & (lvl <= hi)
        if m.sum() < 20:
            continue
        # Median of squared residuals of a Gaussian is 0.4549 * variance.
        xs.append(np.median(lvl[m]))
        ys.append(np.median(var[m]) / 0.4549)
    xs, ys = np.array(xs), np.array(ys)
    A = np.stack([np.ones_like(xs), np.maximum(xs, 0)], 1)
    (a, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
    if b < 0:
        a, b = float(np.median(ys)), 0.0
    return max(float(a), 1e-10), max(float(b), 0.0)


def site_variance(cfa: Cfa, ab=None) -> np.ndarray:
    a, b = estimate_noise(cfa) if ab is None else ab
    return a + b * np.maximum(cfa.v, 0)
