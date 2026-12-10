"""Gate 5: Multi-channel block-Hankel numerical rank and batched SVD speed."""
from __future__ import annotations

import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..scenes import SCENES
from . import GateResult

ENERGY_MIN = 0.95
TIME_MAX = 0.50


def block_hankel_patches(rgb: np.ndarray, patch: int = 6, k: int = 3, stride: int = 4) -> np.ndarray:
    """For each strided (patch x patch x 3) patch, build a ((patch-k+1)^2, 3*k*k)
    multi-channel block-Hankel matrix. Default: (16, 27) per patch."""
    sub = sliding_window_view(rgb, (k, k), axis=(0, 1))
    h0, w0 = sub.shape[:2]
    sub = sub.reshape(h0, w0, 3 * k * k)
    m = patch - k + 1
    blk = sliding_window_view(sub, (m, m), axis=(0, 1))[::stride, ::stride]
    n_p = blk.shape[0] * blk.shape[1]
    return blk.reshape(n_p, 3 * k * k, m * m).swapaxes(1, 2)


def gate() -> GateResult:
    energies = {}
    for name in ("weave", "bricks", "colour_edges", "zoneplate_colour"):
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        rgb = rgbf[o:o + 128, o:o + 128]
        H = block_hankel_patches(rgb, patch=6, k=3, stride=4)
        sv = np.linalg.svd(H, compute_uv=False)
        e3 = (sv[:, :3] ** 2).sum(axis=1) / np.maximum((sv ** 2).sum(axis=1), 1e-12)
        energies[name] = float(np.median(e3))

    dummy = np.random.default_rng(0).random((256, 256, 3))
    t0 = time.perf_counter()
    H256 = block_hankel_patches(dummy, patch=6, k=3, stride=4)
    np.linalg.svd(H256, full_matrices=False)
    dt = time.perf_counter() - t0

    key_min = min(energies["weave"], energies["colour_edges"])
    alive = key_min >= ENERGY_MIN and dt <= TIME_MAX
    return GateResult(
        idea="5_hankel",
        alive=alive,
        value=float(key_min),
        threshold=ENERGY_MIN,
        detail={"rank3_energy": energies, "svd_256_s": round(dt, 4), "n_matrices": int(H256.shape[0])},
    )
