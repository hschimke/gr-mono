"""Lateral chromatic aberration: how far the R and B images sit from G,
growing with radius. Measured by phase correlation on block planes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import GateResult, block_files, channel_planes

TILE = 64          # blocks
MIN_PEAK = 0.05    # tiles with a weaker correlation peak carry no texture
GATE = 0.25        # photosites at 0.9 r_max


@dataclass
class CaFit:
    centre: np.ndarray
    k: dict
    t: dict
    shift_outer: dict
    tiles: int


def planes_of(cfa) -> np.ndarray:
    v = cfa.v[: cfa.v.shape[0] // 2 * 2, : cfa.v.shape[1] // 2 * 2]
    h, w = v.shape
    return v.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)


def _shift(a, b, win):
    """Sub-pixel (dy, dx) such that b(p) ~ a(p - shift), and the peak height."""
    A = np.fft.fft2((a - a.mean()) * win)
    B = np.fft.fft2((b - b.mean()) * win)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    n = c.shape[0]

    def para(m, z, p):
        den = m - 2 * z + p
        return 0.0 if den == 0 else 0.5 * (m - p) / den
    dy = iy + para(c[iy - 1, ix], c[iy, ix], c[(iy + 1) % n, ix])
    dx = ix + para(c[iy, ix - 1], c[iy, ix], c[iy, (ix + 1) % n])
    dy = dy - n if dy > n / 2 else dy
    dx = dx - n if dx > n / 2 else dx
    return _refine(a, b, win, np.array([dy, dx])), float(c[iy, ix])


def _refine(a, b, win, s, iters=4):
    """Lucas-Kanade refinement of the shift: the parabolic peak fit is
    pulled toward whole pixels (0.5 photosite read as 0.22). Move b back by
    the current estimate (Fourier shift), then solve b' - a = -grad(a) . d
    by weighted least squares."""
    from scipy.ndimage import fourier_shift
    a0 = a - a.mean()
    gy, gx = np.gradient(a0)
    w = win.ravel()
    A = -np.stack([gy.ravel(), gx.ravel()], 1) * w[:, None]
    for _ in range(iters):
        bs = np.real(np.fft.ifft2(fourier_shift(np.fft.fft2(b - b.mean()), -s)))
        d, *_ = np.linalg.lstsq(A, (bs - a0).ravel() * w, rcond=None)
        s = s + d
        if np.abs(d).max() < 1e-4:
            break
    return s


def measure(planes: np.ndarray, pattern=((0, 1), (1, 2))) -> CaFit:
    r, g, b = channel_planes(planes, pattern)
    h, w = g.shape
    centre = np.array([(h - 1) / 2, (w - 1) / 2])
    win = np.outer(np.hanning(TILE), np.hanning(TILE))
    k, t, outer = {}, {}, {}
    rmax = np.hypot(*centre)
    n_tiles = 0
    for name, ch in (("R", r), ("B", b)):
        rows = []
        for y0 in range(0, h - TILE + 1, TILE):
            for x0 in range(0, w - TILE + 1, TILE):
                gt, ct = g[y0:y0 + TILE, x0:x0 + TILE], ch[y0:y0 + TILE, x0:x0 + TILE]
                if gt.std() < 1e-4:
                    continue
                s, peak = _shift(gt, ct, win)
                if peak < MIN_PEAK or np.abs(s).max() > 4:
                    continue
                p = np.array([y0 + TILE / 2 - 0.5, x0 + TILE / 2 - 0.5]) - centre
                rows.append((p, s, peak))
        n_tiles = max(n_tiles, len(rows))
        if len(rows) < 6:
            k[name], t[name], outer[name] = 0.0, np.zeros(2), 0.0
            continue
        # shift = t + k * p, both components, weighted by peak height
        A, y, wt = [], [], []
        for p, s, pk in rows:
            A += [[1, 0, p[0]], [0, 1, p[1]]]
            y += [s[0], s[1]]
            wt += [pk, pk]
        A, y, wt = np.array(A), np.array(y), np.sqrt(np.array(wt))
        sol, *_ = np.linalg.lstsq(A * wt[:, None], y * wt, rcond=None)
        t[name], k[name] = sol[:2], float(sol[2])
        outer[name] = abs(k[name]) * 0.9 * rmax * 2  # blocks to photosites
    return CaFit(centre, k, t, outer, n_tiles)


def gate() -> GateResult:
    from ..cfa import load_blocks
    per = {}
    for f in block_files():
        planes, _, meta = load_blocks(f)
        fit = measure(planes, meta["pattern"])
        per[f.name.removesuffix("_blocks.npy")] = {"R": round(fit.shift_outer["R"], 3),
                                                    "B": round(fit.shift_outer["B"], 3), "tiles": fit.tiles}
    vals = [max(v["R"], v["B"]) for v in per.values()]
    value = float(np.median(vals))
    return GateResult("ca", value >= GATE, value, GATE, per)
