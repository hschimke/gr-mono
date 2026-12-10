"""E: B as a per-photosite gain, the form ported to grmono.

grmono's rule is that neighbours may set a photosite's gain, never its value.
B almost obeys it already: with the hue ratios c1, c2 from its edge-aware
diffusion, L = u / f with f = 1 + c1*s1 + c2*s2, and its mono is L times a
weighted colour factor, so mono = u * G with G set by the neighbourhood.
Where the site's channel has little local signal (a weak channel under a
saturated light, or deep shadow), B swaps in an additive L built from
neighbours. Here the gain fades instead to the neutral gain (hue unknown,
treat the site as grey), as pixel-local fades to the white-balance gain. The
fade follows the noise model, as D's per-site trust does: the channel's local
signal d = f * base is trusted by d^2 / (d^2 + FLOOR^2 + NOISE_K^2 var(d)).
A photosite that reads zero stays zero.

Result: a negative one, kept as the record (REPORT.md, "Porting B"). Where
fine detail fools the hue estimate, f is wrong and can be near zero; B
survives those sites only because its fallback there is built from
neighbours. Any gain-only fallback has to assume a colour, and grey is badly
wrong on coloured detail: zone plate 16.9 dB against B's 26.7.
"""
from __future__ import annotations

import numpy as np

from .carrier import ratios
from .cfa import Cfa, carriers, colour_map, m_white
from .compose import apply_clip_rule, wb_gains
from .diffusion import diffused_products
from .noise import estimate_noise

FLOOR = 1 / 4096   # as pixel-local's LOCAL_GAIN_FLOOR, in normalised units
NOISE_K = 2.0      # trust the ratio once the channel's local signal is this many noise sigmas


def edge_gains(cfa: Cfa) -> np.ndarray:
    """The gain each photosite's normalised value is multiplied by."""
    u, cur = diffused_products(cfa)
    c1, c2, dark = ratios(*cur)
    s1, s2 = carriers(cfa.pattern, u.shape)
    f = 1 + c1 * s1 + c2 * s2
    g = wb_gains(cfa)
    w = cfa.weights / g
    norm = cfa.weights.sum() * m_white(cfa)
    colour = w[0] * (1 + c1 + c2) + w[1] * (1 - c1) + w[2] * (1 + c1 - c2)
    g_ratio = colour / (np.maximum(f, 1e-3) * norm)
    g_neutral = w.sum() / norm
    gc = g[colour_map(cfa.pattern, u.shape)]
    a, b = estimate_noise(cfa)
    d = f * cur[0] / gc                      # the channel's local signal, normalised units
    var = a + b * np.maximum(d, 0)
    t = d * d / (d * d + FLOOR**2 + NOISE_K**2 * var)
    t = np.where(dark | (d <= 0), 0.0, t)
    return (t * g_ratio + (1 - t) * g_neutral) * gc


def edge_gain_method(cfa: Cfa) -> np.ndarray:
    return apply_clip_rule(cfa, cfa.v * edge_gains(cfa))
