"""Gate 7: Does 2D local LPC compressibility prefer sharp truth over both
blurry bilinear and Bayer-gridded pixel mode?"""
from __future__ import annotations

import numpy as np

from ..baselines import pixel as pixel_mode
from ..cases import baseline, case
from . import GateResult

GRID_OVERHEAD_MIN = 0.15


def tile_lpc_bits(img: np.ndarray, tile: int = 16, reg: float = 1e-6) -> float:
    """Mean 0.5*log2(var_residual + 1e-8) across non-overlapping tiles using a
    4-tap causal 2D linear predictor (W, N, NW, NE) + intercept."""
    h, w = img.shape
    ty, tx = h // tile, w // tile
    bits = []
    eye = reg * np.eye(5)
    for r in range(ty):
        for c in range(tx):
            p = img[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
            y = p[1:, 1:-1].ravel()
            X = np.column_stack([
                p[1:, :-2].ravel(),
                p[:-1, 1:-1].ravel(),
                p[:-1, :-2].ravel(),
                p[:-1, 2:].ravel(),
                np.ones_like(y),
            ])
            w_coef = np.linalg.solve(X.T @ X + eye, X.T @ y)
            res = y - X @ w_coef
            bits.append(0.5 * np.log2(float(np.mean(res * res)) + 1e-8))
    return float(np.mean(bits))


def gate() -> GateResult:
    detail = {}
    overheads = []
    blur_wins = False
    for name in ("zoneplate_colour", "weave", "colour_edges", "texture"):
        c = case(name, 0, None, 128)
        t = np.minimum(c.truth, 1.0)
        bil = np.minimum(baseline("bilinear", name, 0, None, 128), 1.0)
        b_out = np.minimum(baseline("B_diffusion", name, 0, None, 128), 1.0)
        px = np.minimum(pixel_mode(c.cfa), 1.0)
        bt, bbil, bb, bpx = (tile_lpc_bits(x) for x in (t, bil, b_out, px))
        floor = 0.5 * np.log2(1e-8)
        oh = (bpx - bt) / max(bt - floor, 1e-6)
        overheads.append(oh)
        detail[name] = {"truth": round(bt, 3), "bilinear": round(bbil, 3),
                        "B": round(bb, 3), "pixel": round(bpx, 3), "grid_oh": round(oh, 3)}
        if name in ("zoneplate_colour", "weave") and bbil < bt:
            blur_wins = True
    mean_oh = float(np.mean(overheads))
    alive = (not blur_wins) and mean_oh >= GRID_OVERHEAD_MIN
    return GateResult(
        idea="7_mdl",
        alive=alive,
        value=mean_oh,
        threshold=GRID_OVERHEAD_MIN,
        detail={"blur_wins_on_zp_or_weave": blur_wins, "scenes": detail},
    )
