"""Monochrome noise: how different is the preview's noise from what a bare
sensor would give at the same exposure?

A Monochrome site collects rho times the photons of the colour sensor's
fullest channel (sensor.photon_ratio). With var = a + b*L in normalised
units, the same exposure rescaled to the same output brightness gives
var_mono(L) = a / rho^2 + b * L / rho."""
from __future__ import annotations

import numpy as np

from . import GateResult, block_files

GATE = 0.15
MID = 0.18


def fit_noise(planes: np.ndarray, clipped: np.ndarray, bins: int = 16) -> tuple[float, float]:
    """(a, b) of var = a + b*v from same-plane second differences along rows."""
    lv, vv = [], []
    for p in planes:
        res = p[:, 1:-1] - (p[:, :-2] + p[:, 2:]) / 2
        ok = ~(clipped[:, 1:-1] | clipped[:, :-2] | clipped[:, 2:])
        lv.append(p[:, 1:-1][ok]); vv.append(res[ok] ** 2 / 1.5)
    lvl, var = np.concatenate(lv), np.concatenate(vv)
    if lvl.size > 2_000_000:
        sel = np.random.default_rng(0).choice(lvl.size, 2_000_000, replace=False)
        lvl, var = lvl[sel], var[sel]
    edges = np.quantile(lvl, np.linspace(0, 1, bins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lvl >= lo) & (lvl <= hi)
        if m.sum() < 50:
            continue
        xs.append(np.median(lvl[m])); ys.append(np.median(var[m]) / 0.4549)
    xs, ys = np.array(xs), np.array(ys)
    A = np.stack([np.ones_like(xs), np.maximum(xs, 0)], 1)
    (a, b), *_ = np.linalg.lstsq(A, ys, rcond=None)
    return max(float(a), 1e-10), max(float(b), 0.0)


def mono_model(ab: tuple[float, float], rho: float) -> tuple[float, float]:
    a, b = ab
    return a / rho ** 2, b / rho


def colour_var(ab, neutral, level=MID) -> float:
    """Pixel-local output variance at a mid-grey, averaged over the four
    sites: each site is scaled by its white-balance gain."""
    a, b = ab
    n = np.asarray(neutral, float) / max(neutral)
    sites = [n[0], n[1], n[1], n[2]]
    return float(np.mean([(a + b * level * s) / s ** 2 for s in sites]))


def gate() -> GateResult:
    from ..cfa import load_blocks
    from ..spectral import sensor
    rho = sensor.photon_ratio(sensor.LIGHTS["d65"])
    fits = {}
    for f in block_files():
        planes, clipped, meta = load_blocks(f)
        sl = (slice(None), slice(None, None, 2), slice(None, None, 2))  # a quarter is plenty
        ab = fit_noise(planes[sl].astype(np.float64), clipped[::2, ::2])
        fits[f.name.removesuffix("_blocks.npy")] = (ab, meta["neutral"])
    order = sorted(fits, key=lambda k: fits[k][0][0] + MID * fits[k][0][1])
    picks = {"lowest": order[0], "median": order[len(order) // 2], "highest": order[-1]}
    detail, devs = {}, []
    for tag, stem in picks.items():
        ab, neutral = fits[stem]
        am, bm = mono_model(ab, rho)
        ratio = float(np.sqrt(colour_var(ab, neutral) / (am + bm * MID)))
        detail[tag] = {"file": stem, "a": ab[0], "b": ab[1], "noise_ratio": round(ratio, 3)}
        devs.append(abs(ratio - 1))
    value = float(max(devs))
    return GateResult("mononoise", value > GATE, value, GATE, {"rho": rho, **detail})
