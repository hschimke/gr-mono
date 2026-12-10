"""Lamp glow: does the unclipped glow around a clipped core keep the lamp's
chromaticity far enough out for one gain to beat local estimates?"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from . import GateResult, block_files, channel_planes

MIN_CORE, MAX_CORE = 4, 5000   # blocks; larger regions are blown sky, not lamps
RINGS = 10
SPREAD = 0.05
GATE = 10.0                    # photosites
FLOOR = 0.02


def find_cores(clipped: np.ndarray) -> np.ndarray:
    lab, n = label(clipped)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = (sizes >= MIN_CORE) & (sizes <= MAX_CORE)
    keep[0] = False
    out = np.where(keep[lab], lab, 0)
    # Relabel 1..m
    ids = np.unique(out[out > 0])
    remap = np.zeros(out.max() + 1, int)
    remap[ids] = np.arange(1, ids.size + 1)
    return remap[out]


def reach_blocks(planes: np.ndarray, clipped: np.ndarray, pattern=((0, 1), (1, 2))) -> list[int]:
    """Per core (in label order): the last ring, counted out from 1, up to
    which the glow's median log-chroma stays within SPREAD of the lamp's
    (the median of rings 1-2)."""
    cores = find_cores(clipped)
    if cores.max() == 0:
        return []
    r, g, b = channel_planes(planes, pattern)
    dist, idx = distance_transform_edt(cores == 0, return_indices=True)
    owner = cores[idx[0], idx[1]]
    ok = (~clipped) & (g > FLOOR) & (r > 0) & (b > 0) & (dist <= RINGS) & (dist > 0)
    ring = np.ceil(dist[ok]).astype(int)
    who = owner[ok]
    lr, lb = np.log(r[ok] / g[ok]), np.log(b[ok] / g[ok])
    order = np.lexsort((ring, who))
    who, ring, lr, lb = who[order], ring[order], lr[order], lb[order]
    keys = who * (RINGS + 1) + ring
    bounds = np.flatnonzero(np.diff(keys)) + 1
    med = {}
    for s, e in zip(np.r_[0, bounds], np.r_[bounds, keys.size]):
        if e - s >= 6:
            med[(who[s], ring[s])] = (lr[s:e], lb[s:e])
    out = []
    for c in range(1, cores.max() + 1):
        inner = [med[(c, k)] for k in (1, 2) if (c, k) in med]
        if not inner:
            out.append(0)
            continue
        lamp = (np.median(np.concatenate([a for a, _ in inner])), np.median(np.concatenate([b for _, b in inner])))
        n = 0
        for k in range(1, RINGS + 1):
            if (c, k) not in med:
                break
            a, b = med[(c, k)]
            dev = max(np.median(np.abs(a - lamp[0])), np.median(np.abs(b - lamp[1])))
            if dev >= SPREAD:
                break
            n = k
        out.append(n)
    return out


def gate() -> GateResult:
    from ..cfa import load_blocks
    per, reaches = {}, []
    for f in block_files():
        planes, clipped, meta = load_blocks(f)
        rb = reach_blocks(planes, clipped, meta["pattern"])
        if rb:
            per[f.name.removesuffix("_blocks.npy")] = {"lamps": len(rb), "median_reach_px": float(np.median(rb) * 2)}
            reaches += rb
    value = float(np.median(reaches) * 2) if reaches else 0.0
    return GateResult("lights", value >= GATE, value, GATE, {"lamps": len(reaches), "files": per})
