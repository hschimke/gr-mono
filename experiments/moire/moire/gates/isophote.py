"""Gate 6: Does sigma_2(J) cleanly separate Bayer false-colour error from real edges/corners?"""
from __future__ import annotations

import numpy as np

from ..carrier import wb_domain
from ..cases import case
from ..cfa import carriers
from ..diffusion import diffuse_carriers
from ..scenes import SCENES
from . import GateResult

RATIO_MIN = 2.0


def jacobian_s2_ratio(rgb: np.ndarray) -> np.ndarray:
    """Compute sigma_2(J) / (sigma_1(J) + 1e-4) for the 3x2 colour Jacobian J."""
    gy, gx = np.gradient(rgb, axis=(0, 1))
    a = (gx * gx).sum(axis=2)
    c = (gy * gy).sum(axis=2)
    b = (gx * gy).sum(axis=2)
    tr = a + c
    disc = np.sqrt(np.maximum((a - c) ** 2 + 4.0 * b * b, 0.0))
    s1 = np.sqrt(np.maximum(0.5 * (tr + disc), 0.0))
    s2 = np.sqrt(np.maximum(0.5 * (tr - disc), 0.0))
    return s2 / (s1 + 1e-4)


def _rgb_from_B(cfa) -> np.ndarray:
    C1, C2, _ = diffuse_carriers(cfa)
    u = wb_domain(cfa)
    s1, s2 = carriers(cfa.pattern, u.shape)
    L = u - C1 * s1 - C2 * s2
    g = cfa.neutral.max() / cfa.neutral
    return np.stack([(L + C1 + C2) / g[0], (L - C1) / g[1], (L + C1 - C2) / g[2]], axis=2)


def gate() -> GateResult:
    ratios = {}
    for name in ("colour_edges", "zoneplate_colour", "text_on_colour", "texture"):
        c = case(name, 0, None, 128)
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        rgb_t = rgbf[o:o + 128, o:o + 128]
        rgb_b = _rgb_from_B(c.cfa)
        p95_t = float(np.percentile(jacobian_s2_ratio(rgb_t), 95))
        p95_b = float(np.percentile(jacobian_s2_ratio(rgb_b), 95))
        ratios[name] = {"truth_p95": p95_t, "B_p95": p95_b, "mult": p95_b / max(p95_t, 1e-6)}
    med_mult = float(np.median([v["mult"] for v in ratios.values()]))
    return GateResult(
        idea="6_isophote",
        alive=med_mult >= RATIO_MIN,
        value=med_mult,
        threshold=RATIO_MIN,
        detail=ratios,
    )
