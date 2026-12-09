"""Carriers to mono, and the clipped-block rule every method shares."""
from __future__ import annotations

import numpy as np

from .cfa import Cfa, alpha_beta, carriers, m_white


def compose(cfa: Cfa, C1: np.ndarray, C2: np.ndarray) -> np.ndarray:
    """L = v - C1*s1 - C2*s2, then m = (L + alpha*C1 + beta*C2) / m_white."""
    s1, s2 = carriers(cfa.pattern, cfa.v.shape)
    a, b = alpha_beta(cfa.weights)
    L = cfa.v - C1 * s1 - C2 * s2
    return (L + a * C1 + b * C2) / m_white(cfa)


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
