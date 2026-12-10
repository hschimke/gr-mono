"""B: edge-aware diffusion of the colour ratios.

The demodulated products (u*s1, u*h, u*vv and u itself) first pass a 3x3
binomial, which zeroes the exact Nyquist carriers at almost no cost in
colour resolution. Perona-Malik diffusion then does the rest of the
low-pass: freely where hue is constant (like pixel-local's wide window) and
hardly at all across hue edges (unlike it). Conductance is gated by hue
gradients, not brightness, so shadows and texture of constant colour are
smoothed while colour boundaries stay sharp. Numerators and denominator
share one conductance, so their ratio is an edge-aware normalised average.
"""
from __future__ import annotations

import numpy as np

from .carrier import (BINOMIAL9, axis_carriers, from_products, lowpass, ratios,
                      wb_domain, estimate_ratio_carriers)
from .cfa import Cfa, carriers
from .compose import apply_clip_rule, blocks_of, compose, wb_gains

BINOMIAL3 = np.array([1.0, 2.0, 1.0]) / 4
DT = 0.2
KAPPA_MULT = 2.0  # kappa = this times the median hue gradient
ITERS = 50
OUTER = 3


def conductance(c1, c2, kappa=None):
    gy1, gx1 = np.gradient(c1)
    gy2, gx2 = np.gradient(c2)
    e = gy1**2 + gx1**2 + gy2**2 + gx2**2
    if kappa is None:
        kappa = KAPPA_MULT * np.sqrt(np.median(e)) + 1e-6
    return 1 / (1 + e / kappa**2), kappa


def diffuse(fields, g, iters: int):
    """Explicit Perona-Malik steps with conductance g (fixed during the
    steps), Neumann borders. Edge conductance is the mean of its two sites."""
    gx = (g[:, 1:] + g[:, :-1]) / 2
    gy = (g[1:, :] + g[:-1, :]) / 2
    out = [f.copy() for f in fields]
    for _ in range(iters):
        for f in out:
            fx = gx * (f[:, 1:] - f[:, :-1])
            fy = gy * (f[1:, :] - f[:-1, :])
            d = np.zeros_like(f)
            d[:, :-1] += fx; d[:, 1:] -= fx
            d[:-1, :] += fy; d[1:, :] -= fy
            f += DT * d
    return out


def seed_ratios(cfa: Cfa, seed: str):
    if seed == "A":
        C1, C2, L = estimate_ratio_carriers(cfa)
    elif seed == "D":
        from .dehum import dehum_carriers
        C1, C2, _ = dehum_carriers(cfa)
        u = wb_domain(cfa)
        s1, s2 = carriers(cfa.pattern, u.shape)
        L = u - C1 * s1 - C2 * s2
    else:
        raise ValueError(seed)
    Ls = np.where(np.abs(L) < 1e-4, 1e-4, L)
    return C1 / Ls, C2 / Ls


def diffuse_carriers(cfa: Cfa, seed: str = "A", iters: int | None = None, kappa=None, outer: int | None = None):
    """(C1, C2, L) with edge-aware diffused ratios."""
    u, cur = diffused_products(cfa, seed, iters, kappa, outer)
    return from_products(cfa, u, *cur)


def diffused_products(cfa: Cfa, seed: str = "A", iters: int | None = None, kappa=None, outer: int | None = None):
    """u and the diffused products (base, P1, Ph, Pv) whose ratios are the hue."""
    iters = ITERS if iters is None else iters
    outer = OUTER if outer is None else outer
    u = wb_domain(cfa)
    ok = ~blocks_of(cfa.clipped)
    s1, _ = carriers(cfa.pattern, u.shape)
    h, vv = axis_carriers(cfa.pattern, u.shape)
    raw = [lowpass(a, ok, BINOMIAL3) for a in (u, u * s1, 2 * u * h, 2 * u * vv)]
    c1, c2 = seed_ratios(cfa, seed)
    cur = raw
    for _ in range(outer):
        g, kappa = conductance(c1, c2, kappa)
        cur = diffuse(raw, g, iters)
        c1, c2, _ = ratios(*cur)
    return u, cur


def diffusion_method(cfa: Cfa, seed: str = "A") -> np.ndarray:
    C1, C2, _ = diffuse_carriers(cfa, seed)
    return apply_clip_rule(cfa, compose(cfa, C1, C2, gains=wb_gains(cfa)))
