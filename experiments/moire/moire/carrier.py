"""A: treat the Bayer grid as moire carriers and demodulate them.

In the white-balanced domain u = g_c*v every photosite obeys
u = L + C1*s1 + C2*s2. Multiplying by a carrier moves its colour signal to
baseband and the luminance out to the carrier's frequency; a low-pass then
keeps the colour. C1 has one carrier, at (pi,pi). C2 has two, h=(-1)^x at
(pi,0) and vv=(-1)^y at (0,pi), with s2 = (h+vv)/2. Each copy of C2 is
contaminated by luminance detail along its own axis, so the two copies are
blended per site, trusting the one that is locally calmer.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter

from .cfa import R, Cfa, carriers
from .compose import apply_clip_rule, blocks_of, compose, wb_gains, colour_map

# Binomial 9-tap low-pass: an 8th-order zero at Nyquist, sigma ~1.4 photosites.
BINOMIAL9 = np.array([1, 8, 28, 56, 70, 56, 28, 8, 1], float) / 256


def lowpass(a: np.ndarray, ok: np.ndarray, k: np.ndarray = BINOMIAL9) -> np.ndarray:
    """Separable low-pass, normalised over the sites with ok=1. Mirror borders
    keep the CFA parity."""
    num, den = a * ok, ok.astype(float)
    for ax in (0, 1):
        num = correlate1d(num, k, axis=ax, mode="mirror")
        den = correlate1d(den, k, axis=ax, mode="mirror")
    return num / np.maximum(den, 1e-12)


def axis_carriers(pattern, shape):
    """h = (-1)^(x - x_R), vv = (-1)^(y - y_R), with s2 = (h + vv)/2."""
    ry, rx = map(int, np.argwhere(np.asarray(pattern) == R)[0])
    hgt, wid = shape
    h = np.where((np.arange(wid) - rx) % 2 == 0, 1.0, -1.0)[None, :].repeat(hgt, 0)
    vv = np.where((np.arange(hgt) - ry) % 2 == 0, 1.0, -1.0)[:, None].repeat(wid, 1)
    return h, vv


def wb_domain(cfa: Cfa) -> np.ndarray:
    return cfa.v * wb_gains(cfa)[colour_map(cfa.pattern, cfa.v.shape)]


def estimate_carriers(cfa: Cfa, k: np.ndarray = BINOMIAL9, blend_sigma: float = 2.0):
    """(C1, C2) in the white-balanced domain."""
    u = wb_domain(cfa)
    ok = ~blocks_of(cfa.clipped)
    s1, _ = carriers(cfa.pattern, u.shape)
    h, vv = axis_carriers(cfa.pattern, u.shape)
    C1 = lowpass(u * s1, ok, k)
    C2h = 2 * lowpass(u * h, ok, k)
    C2v = 2 * lowpass(u * vv, ok, k)
    C2 = blend_axes(C2h, C2v, blend_sigma)
    return C1, C2


def blend_axes(C2h, C2v, sigma: float = 2.0):
    """Trust each C2 copy by how calm it is: inverse local gradient energy."""
    def energy(a):
        gy, gx = np.gradient(a)
        return gaussian_filter(gy * gy + gx * gx, sigma, mode="mirror")

    eh, ev = energy(C2h), energy(C2v)
    eps = 1e-12 + 1e-6 * (eh.mean() + ev.mean())
    wh, wv = 1 / (eh + eps), 1 / (ev + eps)
    return (wh * C2h + wv * C2v) / (wh + wv)


def carrier_method(cfa: Cfa) -> np.ndarray:
    """Additive demodulation (Dubois-style)."""
    C1, C2 = estimate_carriers(cfa)
    return apply_clip_rule(cfa, compose(cfa, C1, C2, gains=wb_gains(cfa)))


RATIO_TRUST = 0.2  # carrier factor below which a site's own value is distrusted


def estimate_ratio_carriers(cfa: Cfa, k: np.ndarray = BINOMIAL9, blend_sigma: float = 2.0):
    """(C1, C2, L) via colour *ratios*: c = LP(u*s)/LP(u) is constant under
    constant hue however the brightness varies, so luminance detail is not
    mistaken for colour. L = u / (1 + c1*s1 + c2*s2) is then exact per site.
    Where that factor is small (a weak channel) the site's own value is
    trusted less and the additive estimate takes over."""
    u = wb_domain(cfa)
    ok = ~blocks_of(cfa.clipped)
    s1, _ = carriers(cfa.pattern, u.shape)
    h, vv = axis_carriers(cfa.pattern, u.shape)
    base = lowpass(u, ok, k)
    P1, Ph, Pv = lowpass(u * s1, ok, k), 2 * lowpass(u * h, ok, k), 2 * lowpass(u * vv, ok, k)
    return from_products(cfa, u, base, P1, Ph, Pv, blend_sigma)


def ratios(base, P1, Ph, Pv, blend_sigma: float = 2.0):
    """Hue fields c1, c2 from low-passed products; zero where it's dark."""
    dark = base < 1e-4
    den = np.where(dark, 1.0, base)
    c1 = np.where(dark, 0.0, P1 / den)
    c2 = np.where(dark, 0.0, blend_axes(Ph / den, Pv / den, blend_sigma))
    return c1, c2, dark


def luminance_from_ratios(cfa: Cfa, u, c1, c2, dark, L_add):
    """L = u / (1 + c.s), trusted by the size of that factor; the additive
    estimate L_add fills in weak sites."""
    s1, s2 = carriers(cfa.pattern, u.shape)
    f = 1 + c1 * s1 + c2 * s2
    L_mul = u / np.where(np.abs(f) < 1e-3, 1e-3, f)
    t = f * f / (f * f + RATIO_TRUST**2)
    t = np.where(dark | (f <= 0), 0.0, t)
    return t * L_mul + (1 - t) * L_add


def from_products(cfa: Cfa, u, base, P1, Ph, Pv, blend_sigma: float = 2.0):
    s1, s2 = carriers(cfa.pattern, u.shape)
    c1, c2, dark = ratios(base, P1, Ph, Pv, blend_sigma)
    L_add = u - P1 * s1 - blend_axes(Ph, Pv, blend_sigma) * s2
    L = luminance_from_ratios(cfa, u, c1, c2, dark, L_add)
    return c1 * L, c2 * L, L


def ratio_carrier_method(cfa: Cfa) -> np.ndarray:
    C1, C2, _ = estimate_ratio_carriers(cfa)
    return apply_clip_rule(cfa, compose(cfa, C1, C2, gains=wb_gains(cfa)))
