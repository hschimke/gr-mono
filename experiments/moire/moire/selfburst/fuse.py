"""Fuse the copies' photosites into measured R, G, B at every site.

Each match maps a copy's photosites, each behind its own colour filter, onto
the reference grid at fractional positions. Per channel they are splatted
into accumulators with a tent kernel (a sample exactly on a site touches
only that site, so even-offset copies add no colour diversity), weighted by
match quality and a per-sample robustness term against the guide. The
reference's own photosite enters at weight 1.

Coverage per site is the smallest over R, G, B of W_c / (W_c + COVER_HALF):
how well every channel is *measured* there, not inferred.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from ..carrier import wb_domain
from ..cfa import Cfa, colour_map
from ..diffusion import diffuse_carriers
from .match import Matches

KERNEL_POW = 1.0    # tent kernel sharpness
MATCH_SCALE = 3.0   # match weight = exp(-cost / MATCH_SCALE)
COVER_HALF = 0.2    # channel weight at which coverage is 0.5; one good sample (≈ 0.8) gives 0.8
ROB_REL = 1.0       # robustness tolerance, relative to the guide: a loose guard only, since B is wrong exactly where copies help
MATCH_BLUR = 1.0    # Gaussian blur of the matching guide, photosites
GUIDE_REL = 0.02    # guide uncertainty added to the matching noise, relative
PRIOR = 1e-6        # weight of the guide where no sample lands


def guide_rgb(cfa: Cfa) -> np.ndarray:
    """B's estimate as (H, W, 3) RGB in the white-balanced domain."""
    C1, C2, L = diffuse_carriers(cfa)
    return np.stack([L + C1 + C2, L - C1, L + C1 - C2], -1)


def match_guide(guide: np.ndarray, noise_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D guide and noise for matching. Any guide built from one mosaic has
    errors that repeat every 2 photosites, so it matches even offsets better
    than odd ones; blurring removes most of that near-Nyquist error, and the
    guide's own uncertainty is added to the noise so odd copies aren't
    rejected for B's mistakes."""
    g = gaussian_filter(guide.mean(-1), MATCH_BLUR, mode="mirror")
    nv = gaussian_filter(np.asarray(noise_var, float) * np.ones(g.shape), MATCH_BLUR, mode="mirror") / 3
    return g, nv + (GUIDE_REL * np.abs(g)) ** 2


def fuse(cfa: Cfa, m: Matches, guide: np.ndarray, noise_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = wb_domain(cfa)
    H, W = u.shape
    cm = colour_map(cfa.pattern, u.shape)
    ok_px = ~cfa.clipped
    nv = np.asarray(noise_var, float) * np.ones_like(u)
    P = m.patch

    # How many reference patches cover each site, so overlapping patches
    # don't count one copy several times against the site's own sample.
    count = np.zeros((H, W))
    for y, x in zip(m.ref_y, m.ref_x):
        count[y:y + P, x:x + P] += 1
    count = np.maximum(count, 1)

    num = np.zeros((3, H * W))
    den = np.zeros((3, H * W))
    own = ok_px.ravel()
    np.add.at(num, (cm.ravel()[own], np.flatnonzero(own)), u.ravel()[own])
    np.add.at(den, (cm.ravel()[own], np.flatnonzero(own)), 1.0)

    live = np.isfinite(m.cost)
    n_idx, k_idx = np.nonzero(live)
    if len(n_idx):
        wm = np.exp(-m.cost[n_idx, k_idx] / MATCH_SCALE)
        dy, dx, gain = m.dy[n_idx, k_idx], m.dx[n_idx, k_idx], m.gain[n_idx, k_idx]
        ry, rx = m.ref_y[n_idx], m.ref_x[n_idx]
        y0 = np.floor(ry + dy).astype(int)
        x0 = np.floor(rx + dx).astype(int)
        iy, ix = np.mgrid[:P, :P]
        sy = np.clip(y0[:, None, None] + iy, 0, H - 1)            # copy photosites (integer)
        sx = np.clip(x0[:, None, None] + ix, 0, W - 1)
        ty = sy - dy[:, None, None]                               # where they land on the reference
        tx = sx - dx[:, None, None]
        val = u[sy, sx] / gain[:, None, None]
        ch = cm[sy, sx]
        good = ok_px[sy, sx]
        base_w = np.broadcast_to(wm[:, None, None], val.shape)
        fy0, fx0 = np.floor(ty).astype(int), np.floor(tx).astype(int)
        ay, ax = ty - fy0, tx - fx0
        for oy, wy in ((0, 1 - ay), (1, ay)):
            for ox, wx in ((0, 1 - ax), (1, ax)):
                yy, xx = fy0 + oy, fx0 + ox
                inb = good & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                yy, xx = np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)
                # The landing site must lie inside the reference patch it was matched for.
                inb &= (yy >= ry[:, None, None]) & (yy < ry[:, None, None] + P) & \
                       (xx >= rx[:, None, None]) & (xx < rx[:, None, None] + P)
                pred = guide[yy, xx, ch]
                tol = 8 * nv[yy, xx] + (ROB_REL * np.abs(pred)) ** 2
                rob = np.exp(-(val - pred) ** 2 / np.maximum(tol, 1e-12))
                w = (wy * wx) ** KERNEL_POW * base_w * rob / count[yy, xx]
                w = np.where(inb, w, 0.0)
                flat = (yy * W + xx).ravel()
                for c in range(3):
                    sel = (ch.ravel() == c)
                    num[c] += np.bincount(flat[sel], (w * val).ravel()[sel], H * W)
                    den[c] += np.bincount(flat[sel], w.ravel()[sel], H * W)

    g = guide.reshape(-1, 3).T
    rgb = ((num + PRIOR * g) / (den + PRIOR)).T.reshape(H, W, 3)
    cov = (den / (den + COVER_HALF)).min(0).reshape(H, W)
    return rgb, cov
