"""The image as its own burst: two passes of match-and-fuse, blended with B
by coverage, then the clipped-block rule."""
from __future__ import annotations

import numpy as np

from ..cfa import Cfa, colour_map, m_white
from ..compose import apply_clip_rule, wb_gains
from ..noise import site_variance
from .fuse import fuse, guide_rgb, match_guide
from .match import find_matches
from . import fuse as _fuse

PASSES = 2


def to_mono(cfa: Cfa, rgb: np.ndarray) -> np.ndarray:
    """White-balanced RGB to mono in merge 4 units (as compose())."""
    w = cfa.weights / wb_gains(cfa)
    return (rgb @ w) / (cfa.weights.sum() * m_white(cfa))


def selfburst_maps(cfa: Cfa) -> dict[str, np.ndarray]:
    g = wb_gains(cfa)
    nv = site_variance(cfa) * g[colour_map(cfa.pattern, cfa.v.shape)] ** 2
    g0 = guide_rgb(cfa)
    b = to_mono(cfa, g0)
    guide, rgb, cov, m = g0, g0, np.zeros(cfa.v.shape), None
    for p in range(PASSES):
        m = find_matches(*match_guide(guide, nv))
        # Pass 1 checks samples loosely against B; later passes tightly against the copies' consensus.
        rgb, cov = fuse(cfa, m, guide, nv, None if p == 0 else _fuse.ROB_REL_REFINE)
        guide = cov[..., None] * rgb + (1 - cov[..., None]) * g0
    mono = cov * to_mono(cfa, rgb) + (1 - cov) * b

    # Accepted copies covering each site, averaged over the patches there.
    acc = (np.exp(-m.cost / _fuse.MATCH_SCALE) * m.struct > 0.5).sum(1)
    copies = np.zeros(cfa.v.shape); count = np.zeros(cfa.v.shape)
    P = m.patch
    for y, x, a in zip(m.ref_y, m.ref_x, acc):
        copies[y:y + P, x:x + P] += a
        count[y:y + P, x:x + P] += 1
    return {"mono": apply_clip_rule(cfa, mono), "coverage": cov, "copies": copies / np.maximum(count, 1)}


def selfburst_method(cfa: Cfa) -> np.ndarray:
    return selfburst_maps(cfa)["mono"]
