"""Idea 7 (revision 1): Two-part MDL / autoregressive 2D LPC compressibility
with brightness-invariant ratio Huber TV.

Keeps the exact additive-carrier LPC data step (which gained +3.32 dB on weave
and +1.84 dB on colour_edges in v0) while replacing additive Huber TV(C) with
brightness-invariant ratio Huber TV(c = C / base) so constant-hue gradients
(grey_ramps, zoneplate_colour) incur zero regularisation bias."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from ..carrier import from_products
from ..cfa import Cfa, carriers
from ..compose import apply_clip_rule, compose, wb_gains
from . import Idea, register
from .hdr_clip import tuned_b_products

_KH = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 0.0]])
_KV = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
_KD = np.array([[0.25, 0.0, 0.25], [0.0, 0.0, 0.0], [0.25, 0.0, 0.25]])


def _fit_tile_lpc(L: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xh = convolve(L, _KH, mode="mirror")
    xv = convolve(L, _KV, mode="mirror")
    xd = convolve(L, _KD, mode="mirror")
    h, w = L.shape
    ah_map = np.full((h, w), 0.35, dtype=np.float64)
    av_map = np.full((h, w), 0.35, dtype=np.float64)
    ad_map = np.full((h, w), 0.30, dtype=np.float64)

    reg = 1e-3 * np.eye(2)
    prior = np.array([0.35, 0.35])
    for r0 in range(0, h, tile):
        r1 = min(r0 + tile, h)
        for c0 in range(0, w, tile):
            c1 = min(c0 + tile, w)
            dh = (xh[r0:r1, c0:c1] - xd[r0:r1, c0:c1]).ravel()
            dv = (xv[r0:r1, c0:c1] - xd[r0:r1, c0:c1]).ravel()
            dy = (L[r0:r1, c0:c1] - xd[r0:r1, c0:c1]).ravel()
            X = np.column_stack([dh, dv])
            ab = np.linalg.solve(X.T @ X + reg, X.T @ dy + reg @ prior)
            ah, av = float(np.clip(ab[0], -0.4, 1.2)), float(np.clip(ab[1], -0.4, 1.2))
            ad = 1.0 - ah - av
            if ad > 0.4:
                s = (1.0 - 0.4) / max(ah + av, 1e-6) if (ah + av) > 0.1 else 0.0
                if s > 0:
                    ah, av, ad = ah * s, av * s, 0.4
                else:
                    ah, av, ad = 0.3, 0.3, 0.4
            elif ad < -0.2:
                ad = -0.2
                rem = 1.2 - (ah + av)
                ah += 0.5 * rem
                av += 0.5 * rem
            ah_map[r0:r1, c0:c1] = ah
            av_map[r0:r1, c0:c1] = av
            ad_map[r0:r1, c0:c1] = ad
    return ah_map, av_map, ad_map


def _apply_A(x: np.ndarray, ah: np.ndarray, av: np.ndarray, ad: np.ndarray) -> np.ndarray:
    return x - (ah * convolve(x, _KH, mode="mirror")
                + av * convolve(x, _KV, mode="mirror")
                + ad * convolve(x, _KD, mode="mirror"))


def _huber_div(f: np.ndarray, delta: float = 0.02) -> np.ndarray:
    dx = f[:, 1:] - f[:, :-1]
    dy = f[1:, :] - f[:-1, :]
    wx = dx / np.sqrt(dx * dx + delta * delta)
    wy = dy / np.sqrt(dy * dy + delta * delta)
    g = np.zeros_like(f)
    g[:, :-1] += wx; g[:, 1:] -= wx
    g[:-1, :] += wy; g[1:, :] -= wy
    return g


def mdl_method(cfa: Cfa, lam_c: float = 0.002, step: float = 0.08) -> np.ndarray:
    u, cur = tuned_b_products(cfa)
    base = np.maximum(cur[0], 0.02)
    C1, C2, _ = from_products(cfa, u, *cur)
    s1, s2 = carriers(cfa.pattern, u.shape)
    C1 = C1.astype(np.float64).copy()
    C2 = C2.astype(np.float64).copy()

    tile = 32
    for _ in range(3):
        L = u - C1 * s1 - C2 * s2
        ah, av, ad = _fit_tile_lpc(L, tile)
        for _ in range(2):
            L = u - C1 * s1 - C2 * s2
            r = _apply_A(L, ah, av, ad)
            ar = _apply_A(r, ah, av, ad)
            # Ratio-domain Huber TV: zero penalty on constant-hue ramps and zone plates
            g1 = -ar * s1 - lam_c * _huber_div(C1 / base) * base
            g2 = -ar * s2 - lam_c * _huber_div(C2 / base) * base
            C1 -= step * g1
            C2 -= step * g2

    return apply_clip_rule(cfa, compose(cfa, C1, C2, gains=wb_gains(cfa)))


def _bar(res: dict) -> tuple[bool, str]:
    homes = ("zoneplate_colour", "weave", "colour_edges")
    gains = [res[s]["psnr"] - res[s]["psnr_of"]["rust_pixel_edge"] for s in homes if s in res]
    mean_gain = float(np.mean(gains)) if gains else float("nan")
    ok = np.isfinite(mean_gain) and mean_gain >= 0.5
    return ok, f"home mean {mean_gain:+.2f} dB vs rust_pixel_edge (need >= +0.5)"


register(Idea(
    "mdl",
    mdl_method,
    home=("zoneplate_colour", "weave", "colour_edges"),
    bar=_bar,
    base="rust_pixel_edge",
))
