"""Find where each small patch of an image recurs elsewhere in the same image,
to a fraction of a photosite.

Search is brute force over integer offsets in a window, using integral
images so each offset costs a few passes over the frame. The K best offsets
per reference patch are then refined to sub-photosite by a parabolic fit of
the cost surface and two Lucas-Kanade steps on the guide.

Cost model: a copy is `gain * reference + noise`. The least-squares gain is
clamped to [GAIN_MIN, GAIN_MAX]; the residual is divided by the noise it
would have if the copy differed only by noise, so a true match costs ~1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

PATCH = 8
STRIDE = 4
SEARCH = 42
K = 8
GAIN_MIN, GAIN_MAX = 0.25, 4.0
LK_STEPS = 2
MIN_OFFSET = None   # copies must be at least this far (Chebyshev); None = half a patch
MAX_UNEXPLAINED = 0.1  # a copy must explain all but this fraction of the patch's structure
TEX_MIN = 4.0       # a reference patch needs this much structure (× its noise) to be matched


@dataclass
class Matches:
    ref_y: np.ndarray   # (N,) int, top-left of each reference patch
    ref_x: np.ndarray
    dy: np.ndarray      # (N, K) float, copy position minus reference position
    dx: np.ndarray
    gain: np.ndarray    # (N, K) copy ≈ gain × reference
    cost: np.ndarray    # (N, K) noise-normalised; ~1 for a perfect match, inf if none
    patch: int = PATCH
    struct: np.ndarray | None = None  # (N, K) in [0, 1]: how fully the copy explains the patch's structure


def _ii(a):
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    out[1:, 1:] = a.cumsum(0).cumsum(1)
    return out


def _box(ii, y, x, p):
    return ii[y + p, x + p] - ii[y, x + p] - ii[y + p, x] + ii[y, x]


def _starts(n, p, s):
    st = list(range(0, n - p + 1, s))
    if st[-1] != n - p:
        st.append(n - p)
    return np.array(st)


def _gain_cost(saa, sbb, sab, p2nv):
    g = np.where(saa > 1e-12, sab / np.maximum(saa, 1e-12), 1.0)
    g = np.clip(g, GAIN_MIN, GAIN_MAX)
    res = np.maximum(sbb - 2 * g * sab + g * g * saa, 0)
    return g, res / (p2nv * (1 + g * g))


def find_matches(guide: np.ndarray, noise_var: np.ndarray, patch: int | None = None,
                 stride: int | None = None, search: int | None = None, k: int | None = None) -> Matches:
    P = PATCH if patch is None else patch
    st = STRIDE if stride is None else stride
    S = SEARCH if search is None else search
    K_ = K if k is None else k
    g = np.asarray(guide, float)
    H, W = g.shape
    ys, xs = _starts(H, P, st), _starts(W, P, st)
    ry, rx = (a.ravel() for a in np.meshgrid(ys, xs, indexing="ij"))
    N = len(ry)

    ii_g, ii_g2, ii_nv = _ii(g), _ii(g * g), _ii(np.asarray(noise_var, float) * np.ones_like(g))
    saa = _box(ii_g2, ry, rx, P)
    nvbar = np.maximum(_box(ii_nv, ry, rx, P) / P**2, 1e-12)
    p2nv = P * P * nvbar
    mean_a = _box(ii_g, ry, rx, P) / P**2
    ac = saa - P * P * mean_a**2
    # Too dark, or too little structure to say where it repeats (B is fine there).
    dark = (mean_a < 2 * np.sqrt(nvbar)) | (ac < TEX_MIN * p2nv)

    min_off = P // 2 if MIN_OFFSET is None else MIN_OFFSET
    per = max(K_ // 4, 1)
    K_ = per * 4
    best_c = np.full((N, K_), np.inf)
    best_oy = np.zeros((N, K_), int)
    best_ox = np.zeros((N, K_), int)
    gp = np.zeros((H + 2 * S, W + 2 * S))
    gp[S:S + H, S:S + W] = g
    rows = np.arange(N)
    for oy in range(max(-S, -(H - P)), min(S, H - P) + 1):
        for ox in range(max(-S, -(W - P)), min(S, W - P) + 1):
            if max(abs(oy), abs(ox)) < min_off:
                continue  # an overlapping shift of a smooth patch is interpolation, not repetition
            cy, cx = ry + oy, rx + ox
            ok = (cy >= 0) & (cy <= H - P) & (cx >= 0) & (cx <= W - P) & ~dark
            if not ok.any():
                continue
            ii_ab = _ii(g * gp[S + oy:S + oy + H, S + ox:S + ox + W])
            cyc, cxc = np.clip(cy, 0, H - P), np.clip(cx, 0, W - P)
            sab = _box(ii_ab, ry, rx, P)
            sbb = _box(ii_g2, cyc, cxc, P)
            _, c = _gain_cost(saa, sbb, sab, p2nv)
            # Ties (exact periodicity) go to the nearest copy.
            c = np.where(ok, c + 1e-6 * (oy * oy + ox * ox), np.inf)
            # Each offset parity class (even/odd in y and x) has its own quota
            # of K/4 slots: copies at even offsets only reduce noise, and a
            # guide derived from the mosaic matches them best, so without a
            # quota they crowd out the copies that carry other colours.
            q = ((oy % 2) * 2 + (ox % 2)) * per
            blk = best_c[:, q:q + per]
            worst = q + np.argmax(blk, axis=1)
            take = c < best_c[rows, worst]
            r = rows[take]
            best_c[r, worst[take]] = c[take]
            best_oy[r, worst[take]] = oy
            best_ox[r, worst[take]] = ox

    dy, dx, gain, cost, struct = _refine(g, ry, rx, best_oy, best_ox, best_c, P, nvbar)
    return Matches(ry, rx, dy, dx, gain, cost, P, struct)


def _patches(img, y0, x0, P):
    """Gather P×P patches at integer top-lefts y0, x0 (any shape) -> (..., P, P)."""
    iy, ix = np.mgrid[:P, :P]
    return img[y0[..., None, None] + iy, x0[..., None, None] + ix]


def _refine(g, ry, rx, oy, ox, c0, P, nvbar):
    H, W = g.shape
    N, K_ = oy.shape
    valid = np.isfinite(c0)
    Y, X = ry[:, None] + oy, rx[:, None] + ox
    Y, X = np.clip(Y, 0, H - P), np.clip(X, 0, W - P)
    A = _patches(g, np.broadcast_to(ry[:, None], (N, K_)), np.broadcast_to(rx[:, None], (N, K_)), P)
    saa = (A * A).sum((-1, -2))
    p2nv = (P * P * nvbar)[:, None]

    def cost_at(yy, xx):
        inb = (yy >= 0) & (yy <= H - P) & (xx >= 0) & (xx <= W - P)
        B = _patches(g, np.clip(yy, 0, H - P), np.clip(xx, 0, W - P), P)
        _, c = _gain_cost(saa, (B * B).sum((-1, -2)), (A * B).sum((-1, -2)), p2nv)
        return np.where(inb, c, np.inf)

    def para(cm, cp, c):
        with np.errstate(invalid="ignore"):
            den = cm - 2 * c + cp
        good = np.isfinite(cm) & np.isfinite(cp) & np.isfinite(c) & (den > 1e-12)
        d = np.where(good, (np.where(good, cm, 0) - np.where(good, cp, 0)) / (2 * np.where(good, den, 1.0)), 0.0)
        return np.clip(d, -0.5, 0.5)

    c = cost_at(Y, X)
    fy = para(cost_at(Y - 1, X), cost_at(Y + 1, X), c)
    fx = para(cost_at(Y, X - 1), cost_at(Y, X + 1), c)

    # Lucas–Kanade on the guide: copy(p + d) ≈ gain × ref(p).
    coef = spline_filter(g, order=3)
    gy, gx = np.gradient(g)
    iy, ix = np.mgrid[:P, :P]
    for _ in range(LK_STEPS):
        py = (Y + fy)[..., None, None] + iy
        px = (X + fx)[..., None, None] + ix
        coords = np.stack([py.ravel(), px.ravel()])
        B = map_coordinates(coef, coords, order=3, prefilter=False, mode="nearest").reshape(A.shape)
        By = map_coordinates(gy, coords, order=1, mode="nearest").reshape(A.shape)
        Bx = map_coordinates(gx, coords, order=1, mode="nearest").reshape(A.shape)
        gain = np.clip(np.where(saa > 1e-12, (A * B).sum((-1, -2)) / np.maximum(saa, 1e-12), 1.0), GAIN_MIN, GAIN_MAX)
        r = B - gain[..., None, None] * A
        jyy, jxx, jxy = (By * By).sum((-1, -2)), (Bx * Bx).sum((-1, -2)), (By * Bx).sum((-1, -2))
        by_, bx_ = (By * r).sum((-1, -2)), (Bx * r).sum((-1, -2))
        det = jyy * jxx - jxy * jxy
        okd = det > 1e-12 * np.maximum(jyy + jxx, 1e-12) ** 2
        sdet = np.where(okd, det, 1.0)
        uy = np.where(okd, (jxx * by_ - jxy * bx_) / sdet, 0.0)
        ux = np.where(okd, (jyy * bx_ - jxy * by_) / sdet, 0.0)
        fy = np.clip(fy - uy, -0.75, 0.75)
        fx = np.clip(fx - ux, -0.75, 0.75)
    fy = np.clip(fy, -(Y), (H - P) - Y)
    fx = np.clip(fx, -(X), (W - P) - X)

    py = (Y + fy)[..., None, None] + iy
    px = (X + fx)[..., None, None] + ix
    B = map_coordinates(coef, np.stack([py.ravel(), px.ravel()]), order=3, prefilter=False,
                        mode="nearest").reshape(A.shape)
    gain, cost = _gain_cost(saa, (B * B).sum((-1, -2)), (A * B).sum((-1, -2)), p2nv)
    dyo, dxo = Y - ry[:, None] + fy, X - rx[:, None] + fx
    # A neighbour offset refined onto the reference itself is not a copy.
    mo = P // 2 if MIN_OFFSET is None else MIN_OFFSET
    valid &= np.maximum(np.abs(dyo), np.abs(dxo)) >= max(mo - 1, 0.75)
    res = ((B - gain[..., None, None] * A) ** 2).sum((-1, -2))
    ac = ((A - A.mean((-1, -2), keepdims=True)) ** 2).sum((-1, -2)) * gain**2
    # Within the noise is not enough where the patch has little structure:
    # the copy must explain most of the structure there is.
    # A smooth ramp, not a cut: 1 below half the limit, 0 at the limit, so a
    # match near the limit can't flip the output on rounding.
    struct = np.clip(2 - 2 * res / np.maximum(MAX_UNEXPLAINED * ac, 1e-30), 0, 1)
    valid &= struct > 0
    cost = np.where(valid, cost, np.inf)
    # Duplicates: different integer starts that refined onto the same copy.
    # Keep the cheapest within 0.75 photosites; the rest would land a fraction
    # off a site and fake colour coverage.
    order = np.argsort(cost, axis=1)
    sy, sx = np.take_along_axis(dyo, order, 1), np.take_along_axis(dxo, order, 1)
    sc = np.take_along_axis(cost, order, 1)
    for j in range(1, K_):
        near = (np.abs(sy[:, :j] - sy[:, j:j + 1]) < 0.75) & (np.abs(sx[:, :j] - sx[:, j:j + 1]) < 0.75) \
            & np.isfinite(sc[:, :j])
        sc[:, j] = np.where(near.any(1), np.inf, sc[:, j])
    cost = np.empty_like(cost)
    np.put_along_axis(cost, order, sc, 1)
    return (Y - ry[:, None] + fy, X - rx[:, None] + fx, np.where(valid, gain, 1.0), cost,
            np.where(np.isfinite(cost), struct, 0.0))
