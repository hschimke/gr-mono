"""C: variational reconstruction.

Find the brightness L (full resolution) and hue fields c1, c2 that together
explain every photosite, u = L * (1 + c1*s1 + c2*s2), with
    E = 1/2 sum wn*(u - L f)^2  +  lam * TV(L)  +  mu * TV(c1, c2)
TV (Huber-smoothed) on the hue lets colour be piecewise constant with sharp
boundaries; a light TV on L only steadies noise. wn is each site's inverse
noise variance, normalised to mean 1; clipped sites get weight 0. Solved by
gradient descent with backtracking (monotone energy), from B's result.
"""
from __future__ import annotations

import numpy as np

from .cfa import Cfa, carriers, m_white
from .carrier import wb_domain
from .compose import apply_clip_rule, wb_gains, colour_map
from .diffusion import diffuse_carriers
from .noise import site_variance

LAM_TV = 1e-3
MU_C = 1e-3
EPS_L = 1e-3
EPS_C = 1e-2


def _grad(F):
    gx = np.zeros_like(F); gy = np.zeros_like(F)
    gx[:, :-1] = F[:, 1:] - F[:, :-1]
    gy[:-1, :] = F[1:, :] - F[:-1, :]
    return gx, gy


def _div(px, py):
    """Negative adjoint of _grad."""
    d = np.zeros_like(px)
    d[:, :-1] += px[:, :-1]; d[:, 1:] -= px[:, :-1]
    d[:-1, :] += py[:-1, :]; d[1:, :] -= py[:-1, :]
    return d


def _tv1(fields, eps):
    gs = [_grad(F) for F in fields]
    n = np.sqrt(sum(gx * gx + gy * gy for gx, gy in gs) + eps * eps)
    val = float(np.sum(n))
    grads = [-_div(gx / n, gy / n) for gx, gy in gs]
    return val, grads


def _tv(fields, eps):
    """Huber TV averaged over the four one-sided discretisations, so the
    energy is mirror-symmetric (forward differences alone are not)."""
    total, acc = 0.0, [np.zeros_like(F) for F in fields]
    for fy in (False, True):
        for fx in (False, True):
            def flip(a):
                return a[::-1 if fy else 1, ::-1 if fx else 1]
            val, grads = _tv1([flip(F) for F in fields], eps)
            total += val / 4
            for a, gr in zip(acc, grads):
                a += flip(gr) / 4
    return total, acc


def solve(cfa: Cfa, lam=None, mu=None, iters: int = 300):
    lam = LAM_TV if lam is None else lam
    mu = MU_C if mu is None else mu
    u = wb_domain(cfa)
    g = wb_gains(cfa)[colour_map(cfa.pattern, u.shape)]
    s1, s2 = carriers(cfa.pattern, u.shape)
    r = site_variance(cfa) * g * g
    r = np.maximum(r, (1e-3 * max(np.mean(np.abs(u)), 1e-4)) ** 2)
    wn = 1 / r
    wn = np.where(cfa.clipped, 0.0, wn / wn.mean())

    C1, C2, L = diffuse_carriers(cfa)
    Ls = np.where(np.abs(L) < 1e-4, 1e-4, L)
    x = [L.copy(), C1 / Ls, C2 / Ls]

    def energy(x, want_grad=True):
        L, c1, c2 = x
        f = 1 + c1 * s1 + c2 * s2
        res = u - L * f
        e = 0.5 * float(np.sum(wn * res * res))
        tl, gl = _tv([L], EPS_L)
        tc, gc = _tv([c1, c2], EPS_C)
        e += lam * tl + mu * tc
        if not want_grad:
            return e, None
        wr = wn * res
        return e, [-wr * f + lam * gl[0], -wr * L * s1 + mu * gc[0], -wr * L * s2 + mu * gc[1]]

    e, gr = energy(x)
    energies = [e]
    step = 1.0
    for _ in range(iters):
        gg = sum(float(np.sum(a * a)) for a in gr)
        if gg == 0:
            energies.append(e)
            continue
        while True:
            xn = [a - step * b for a, b in zip(x, gr)]
            en, _ = energy(xn, want_grad=False)
            if en <= e - 0.5 * step * gg or step < 1e-12:
                break
            step *= 0.5
        if en <= e:
            x = xn
            e, gr = energy(x)
        energies.append(e)
        step *= 2
    return x[0], x[1], x[2], energies


def variational_method(cfa: Cfa, lam=None, mu=None, iters: int = 300) -> np.ndarray:
    L, c1, c2, _ = solve(cfa, lam, mu, iters)
    ch = np.stack([L * (1 + c1 + c2), L * (1 - c1), L * (1 + c1 - c2)])
    w = cfa.weights / wb_gains(cfa)
    m = np.tensordot(w, ch, 1) / (cfa.weights.sum() * m_white(cfa))
    return apply_clip_rule(cfa, m)
