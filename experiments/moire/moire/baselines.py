"""Reference methods: merge 4 (repeated), pixel, a port of Rust pixel-local,
and a bilinear demosaic. Same signature as every method: Cfa -> (H, W) in
merge 4 units, no clamp."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, correlate1d

from .cfa import Cfa, G, colour_map, m_white

LOCAL_GAIN_SIGMA = 2.0
LOCAL_GAIN_FLOOR = 1.0 / 4096.0


def _shares(cfa: Cfa) -> np.ndarray:
    """(2, 2) merge 4 factor per position, as Rust merge4_shares."""
    w = cfa.weights
    mw = m_white(cfa)
    sh = np.where(cfa.pattern == G, w[G] / 2, w[cfa.pattern])
    return sh / (w.sum() * mw)


def _blocks(a: np.ndarray) -> np.ndarray:
    """(H, W) -> (4, by, bx), positions in [r*2+c] order."""
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    b = a[:h, :w].reshape(h // 2, 2, w // 2, 2)
    return b.transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)


def _unblock(per_block: np.ndarray, shape) -> np.ndarray:
    """(by, bx) -> (H, W) by repetition; odd tails take the last block."""
    h, w = shape
    by, bx = per_block.shape
    yy = np.minimum(np.arange(h) // 2, by - 1)
    xx = np.minimum(np.arange(w) // 2, bx - 1)
    return per_block[yy][:, xx]


def merge4_block(cfa: Cfa) -> np.ndarray:
    return np.tensordot(_shares(cfa).reshape(4), _blocks(cfa.v), 1)


def merge4_up(cfa: Cfa) -> np.ndarray:
    return _unblock(merge4_block(cfa), cfa.v.shape)


def pixel(cfa: Cfa) -> np.ndarray:
    c = colour_map(cfa.pattern, cfa.v.shape)
    g = cfa.neutral.max() / cfa.neutral
    return cfa.weights[c] * g[c] * cfa.v


def gauss_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Rust `blur`: truncated at ceil(3 sigma), renormalised at the edges."""
    r = int(np.ceil(3 * sigma))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma * sigma))
    ones = np.ones_like(a)
    out, norm = a, ones
    for ax in (1, 0):
        out = correlate1d(out, k, axis=ax, mode="constant")
        norm = correlate1d(norm, k, axis=ax, mode="constant")
    return out / norm


def _pixel_local_parts(cfa: Cfa, sigma: float):
    vb = _blocks(cfa.v)
    sh = _shares(cfa).reshape(4)
    m = np.tensordot(sh, vb, 1)
    ok = ~_blocks(cfa.clipped).any(axis=0)
    okf = ok.astype(float)
    num = gauss_blur(m * okf, sigma)
    gains = []
    for p in range(4):
        col = cfa.pattern.reshape(4)[p]
        g = cfa.neutral.max() / cfa.neutral[col]
        d = gauss_blur(vb[p] * okf, sigma)
        trust = d * d / (d * d + LOCAL_GAIN_FLOOR**2)
        ratio = np.maximum(num, 0) / np.where(d > 0, d, 1)
        gains.append(np.where(d <= 0, g, trust * ratio + (1 - trust) * g))
    gains = np.stack(gains)  # (4, by, bx)
    h, w = cfa.v.shape
    yy, xx = np.mgrid[0:h, 0:w]
    p = (yy % 2) * 2 + xx % 2
    k = gains[p, np.minimum(yy // 2, gains.shape[1] - 1), np.minimum(xx // 2, gains.shape[2] - 1)]
    return k, ok, m


def pixel_local_gains(cfa: Cfa, sigma: float = LOCAL_GAIN_SIGMA) -> np.ndarray:
    """(H, W) per-site gain k of the first pixel-local: out = k * v."""
    return _pixel_local_parts(cfa, sigma)[0]


def pixel_local(cfa: Cfa, sigma: float = LOCAL_GAIN_SIGMA) -> np.ndarray:
    k, ok, m = _pixel_local_parts(cfa, sigma)
    h, w = cfa.v.shape
    out = k * cfa.v
    return np.where(_unblock(ok, (h, w)), out, _unblock(m, (h, w)))


def bilinear(cfa: Cfa) -> np.ndarray:
    from .compose import apply_clip_rule

    c = colour_map(cfa.pattern, cfa.v.shape)
    kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
    krb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
    rgb = []
    for ch, k in ((0, krb), (1, kg), (2, krb)):
        mask = (c == ch).astype(float)
        num = convolve(cfa.v * mask, k, mode="mirror")
        den = convolve(mask, k, mode="mirror")
        rgb.append(np.where(mask > 0, cfa.v, num / den))
    rgb = np.stack(rgb, -1)
    w = cfa.weights
    return apply_clip_rule(cfa, (rgb @ w) / (w.sum() * m_white(cfa)))
