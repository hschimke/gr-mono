"""Wide where hue is smooth, narrow at hue edges.

Pixel-local's wide window (Gaussian sigma 4 photosites) is the best estimate
of colour wherever hue is constant: it rejects the most brightness leaking
into the colour estimate. B's narrow edge-aware window is better within a
few photosites of a hue edge. The switch is the gradient of the *wide* hue
field: brightness detail near Nyquist barely survives the wide window, so
it rarely fires the switch, while a real hue edge still leaves a ramp
about sigma wide. The switch is dilated to cover the whole span where the
wide estimate is wrong, then softened so the blend has no seam.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, grey_dilation

from .baselines import pixel_local
from .carrier import axis_carriers, ratios, wb_domain
from .cfa import Cfa, carriers
from .compose import apply_clip_rule, blocks_of
from .compose import compose, wb_gains
from .diffusion import diffuse_carriers

WIDE_SIGMA = 4.0   # photosites: pixel-local's 2 blocks
EDGE_TAU = 0.08    # hue-ratio gradient per photosite at which the switch is ~63% on
EDGE_ONLY_TAU = 0.08  # EDGE_TAU for the edge-only variant, tuned on its own
EDGE_ONLY_DILATE = 9  # DILATE for the edge-only variant
DILATE = 9         # photosites the switch is widened by (about 2 sigma)
SOFTEN = 1.0       # Gaussian softening of the switch
# Second trigger: narrow (B) and wide hue estimates disagree. It fires on fine
# coloured detail the wide field averages away, but equally on brightness
# detail aliasing into colour, which looks the same locally. Off (inf) by
# default; tuning decides.
DISAGREE_TAU = float("inf")


def _wide(a, ok):
    num = gaussian_filter(a * ok, WIDE_SIGMA, mode="mirror")
    den = gaussian_filter(ok.astype(float), WIDE_SIGMA, mode="mirror")
    return num / np.maximum(den, 1e-12)


def edge_weight(cfa: Cfa, narrow=None, disagree_tau: float | None = None,
                edge_tau: float | None = None, dilate: int | None = None) -> np.ndarray:
    """0 where the wide window can be trusted, 1 at and around hue edges.
    `narrow` is B's (C1, C2, L), computed here if the trigger needs it."""
    u = wb_domain(cfa)
    ok = ~blocks_of(cfa.clipped)
    s1, _ = carriers(cfa.pattern, u.shape)
    h, vv = axis_carriers(cfa.pattern, u.shape)
    c1, c2, _ = ratios(_wide(u, ok), _wide(u * s1, ok), 2 * _wide(u * h, ok), 2 * _wide(u * vv, ok))
    g1y, g1x = np.gradient(c1)
    g2y, g2x = np.gradient(c2)
    e = np.sqrt(g1y**2 + g1x**2 + g2y**2 + g2x**2)
    et = EDGE_TAU if edge_tau is None else edge_tau
    w = 1 - np.exp(-((e / et) ** 2))
    dt = DISAGREE_TAU if disagree_tau is None else disagree_tau
    if np.isfinite(dt):
        C1, C2, L = diffuse_carriers(cfa) if narrow is None else narrow
        Ls = np.where(np.abs(L) < 1e-4, 1e-4, L)
        d = np.hypot(C1 / Ls - c1, C2 / Ls - c2)
        w = np.maximum(w, 1 - np.exp(-((d / dt) ** 2)))
    dl = DILATE if dilate is None else dilate
    w = grey_dilation(w, size=(dl, dl), mode="nearest")
    return np.clip(gaussian_filter(w, SOFTEN, mode="nearest"), 0, 1)


def hybrid_method(cfa: Cfa, disagree_tau: float | None = None, edge_tau: float | None = None,
                  dilate: int | None = None) -> np.ndarray:
    narrow = diffuse_carriers(cfa)
    w = edge_weight(cfa, narrow, disagree_tau, edge_tau, dilate)
    b = compose(cfa, narrow[0], narrow[1], gains=wb_gains(cfa))
    out = (1 - w) * pixel_local(cfa) + w * b
    return apply_clip_rule(cfa, out)


def edge_only_method(cfa: Cfa) -> np.ndarray:
    """The hue-edge switch alone, with its own threshold."""
    return hybrid_method(cfa, disagree_tau=float("inf"), edge_tau=EDGE_ONLY_TAU, dilate=EDGE_ONLY_DILATE)
