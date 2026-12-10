"""Palettes: can a frame's colours be explained by a few hundred materials?"""
from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

from . import GateResult, block_files, channel_planes

TOL = 0.1
GATE = 0.20
FLOOR = 0.02


def chroma_points(planes, clipped=None, pattern=((0, 1), (1, 2))) -> np.ndarray:
    r, g, b = channel_planes(planes, pattern)
    ok = (g > FLOOR) & (r > 0) & (b > 0)
    if clipped is not None:
        ok &= ~clipped
    return np.stack([np.log(r[ok] / g[ok]), np.log(b[ok] / g[ok])], 1)


def fit(points: np.ndarray, k: int, n_fit: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sel = points if len(points) <= n_fit else points[rng.choice(len(points), n_fit, replace=False)]
    k = min(k, len(sel))
    centres, _ = kmeans2(sel, k, minit="++", seed=seed)
    return centres


def uncovered(points: np.ndarray, centres: np.ndarray, n_eval: int = 200000) -> float:
    rng = np.random.default_rng(1)
    pts = points if len(points) <= n_eval else points[rng.choice(len(points), n_eval, replace=False)]
    d, _ = cKDTree(centres).query(pts)
    return float(np.mean(d > TOL))


def uncovered_share(planes, k: int, clipped=None, pattern=((0, 1), (1, 2))) -> float:
    pts = chroma_points(planes, clipped, pattern)
    return uncovered(pts, fit(pts, k))


def gate() -> GateResult:
    from ..cfa import load_blocks
    per, shares = {}, []
    for f in block_files():
        planes, clipped, meta = load_blocks(f)
        pts = chroma_points(planes, clipped, meta["pattern"])
        res = {k: uncovered(pts, fit(pts, k)) for k in (32, 64, 128, 256)}
        k95 = next((k for k, s in res.items() if s <= 0.05), None)
        per[f.name.removesuffix("_blocks.npy")] = {"uncovered_256": round(res[256], 4), "k95": k95}
        shares.append(res[256])
    value = float(np.median(shares))
    k95s = [v["k95"] for v in per.values() if v["k95"]]
    return GateResult("palette", value <= GATE, value, GATE,
                      {"median_k95": float(np.median(k95s)) if k95s else None, "files": per})
