"""Carriers to mono, and the clipped-block rule every method shares."""
from __future__ import annotations

import numpy as np

from .cfa import Cfa, alpha_beta, carriers, colour_map, m_white


def wb_gains(cfa: Cfa) -> np.ndarray:
    """Per-channel white-balance gains max(n)/n_c: neutrals become R=G=B."""
    return cfa.neutral.max() / cfa.neutral


def compose(cfa: Cfa, C1: np.ndarray, C2: np.ndarray, gains=None) -> np.ndarray:
    """Carriers to mono in merge 4 units.

    Without gains the carriers are in the raw domain: L = v - C1*s1 - C2*s2,
    m = (L + alpha*C1 + beta*C2) / m_white. With gains g the carriers were
    estimated on u = g_c*v (white-balanced, so greys carry no carrier); each
    channel is then divided back by its gain before weighting.
    """
    s1, s2 = carriers(cfa.pattern, cfa.v.shape)
    if gains is None:
        a, b = alpha_beta(cfa.weights)
        L = cfa.v - C1 * s1 - C2 * s2
        return (L + a * C1 + b * C2) / m_white(cfa)
    g = np.asarray(gains, float)
    u = cfa.v * g[colour_map(cfa.pattern, cfa.v.shape)]
    L = u - C1 * s1 - C2 * s2
    w = cfa.weights / g
    m = w[0] * (L + C1 + C2) + w[1] * (L - C1) + w[2] * (L + C1 - C2)
    return m / (cfa.weights.sum() * m_white(cfa))


def blocks_of(mask: np.ndarray) -> np.ndarray:
    """Per-photosite flag: does its 2x2 block contain a True? (Even sizes; an
    odd trailing row or column joins the block before it.)"""
    h, w = mask.shape
    by, bx = max(h // 2, 1), max(w // 2, 1)
    m = mask[: by * 2, : bx * 2].reshape(by, 2, bx, 2).any(axis=(1, 3))
    yy = np.minimum(np.arange(h) // 2, by - 1)
    xx = np.minimum(np.arange(w) // 2, bx - 1)
    return m[yy][:, xx]


def apply_clip_rule(cfa: Cfa, out: np.ndarray) -> np.ndarray:
    from .baselines import merge4_up

    bad = blocks_of(cfa.clipped)
    if not bad.any():
        return out
    return np.where(bad, merge4_up(cfa), out)
