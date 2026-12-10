"""Gate 8: Vectorized radius-1 unbalanced optimal transport (Sinkhorn) between G1 and G2."""
from __future__ import annotations

import time

import numpy as np

from ..metrics import psnr_masked
from ..scenes import SCENES
from . import GateResult

GAIN_DB_MIN = 1.0
TIME_MAX = 0.50


def sinkhorn_g12(g1: np.ndarray, g2: np.ndarray, iters: int = 5,
                 eps: float = 0.05, rho: float = 0.5) -> np.ndarray:
    """Vectorized radius-1 UOT midpoint barycenter between two shifted planes."""
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    costs = np.array([(dy * dy + dx * dx) * 0.5 for dy, dx in offsets], dtype=np.float64)
    K = np.exp(-costs / eps)
    tau = rho / (rho + eps)

    a = np.maximum(g1, 1e-4)
    b = np.maximum(g2, 1e-4)
    u = np.ones_like(a)
    v = np.ones_like(b)

    def _conv(x: np.ndarray, flip: bool = False) -> np.ndarray:
        pad = np.pad(x, 1, mode="edge")
        h, w = x.shape
        acc = np.zeros_like(x)
        for idx, (dy, dx) in enumerate(offsets):
            sy = 1 - dy if flip else 1 + dy
            sx = 1 - dx if flip else 1 + dx
            acc += K[idx] * pad[sy:sy + h, sx:sx + w]
        return acc

    for _ in range(iters):
        Kv = np.maximum(_conv(v, False), 1e-12)
        u = (a / Kv) ** tau
        Ktu = np.maximum(_conv(u, True), 1e-12)
        v = (b / Ktu) ** tau

    pad_v = np.pad(v, 1, mode="edge")
    h, w = a.shape
    num = np.zeros_like(a)
    for idx, (dy, dx) in enumerate(offsets):
        vj = pad_v[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        pij = u * K[idx] * vj
        num += pij * 0.5
        sy, sx = 1 - dy, 1 - dx
        pad_p = np.pad(pij, 1, mode="edge")
        num += pad_p[sy:sy + h, sx:sx + w] * 0.5
    return num


def gate() -> GateResult:
    gains = {}
    for name in ("neutral_detail", "colour_edges"):
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        g_true = rgbf[o:o + 128, o:o + 128, 1]
        g1 = g_true[0::2, 1::2]
        g2 = g_true[1::2, 0::2]
        mid_true = 0.5 * (g_true[0::2, 0::2] + g_true[1::2, 1::2])
        bil = 0.5 * (g1 + g2)
        uot_mid = sinkhorn_g12(g1, g2, iters=5, eps=0.05, rho=0.5)
        gy, gx = np.gradient(mid_true)
        em = np.hypot(gy, gx)
        edge = em >= np.percentile(em, 80)
        gains[name] = float(psnr_masked(uot_mid, mid_true, edge) - psnr_masked(bil, mid_true, edge))

    rng = np.random.default_rng(0)
    a256, b256 = rng.random((256, 256)) + 0.1, rng.random((256, 256)) + 0.1
    t0 = time.perf_counter()
    sinkhorn_g12(a256, b256, iters=5)
    dt = time.perf_counter() - t0

    best_gain = max(gains.values())
    alive = best_gain >= GAIN_DB_MIN and dt <= TIME_MAX
    return GateResult(
        idea="8_uot",
        alive=alive,
        value=float(best_gain),
        threshold=GAIN_DB_MIN,
        detail={"edge_gains_db": gains, "time_256_s": round(dt, 4)},
    )
