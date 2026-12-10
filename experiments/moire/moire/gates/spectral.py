"""Gates for idea 4.

4a, tone: is a Monochrome's response far from any fixed RGB weighting?
4b, feasible colour: do today's estimates imply colours no surface can give?"""
from __future__ import annotations

import numpy as np

from . import DATA, GateResult

TONE_GATE = 0.02
FEASIBLE_GATE = 0.001


def gate_tone(n: int = 10000) -> GateResult:
    from ..spectral import sensor
    rng = np.random.default_rng(0)
    refl = rng.uniform(0, 1, (n, 8)) @ sensor.basis()
    per = {}
    for k, light in sensor.LIGHTS.items():
        r = sensor.response(refl, light)
        rgb, mono = r[:, :3], r[:, 3]
        w, *_ = np.linalg.lstsq(rgb, mono, rcond=None)
        err = np.abs(rgb @ w - mono) / mono
        per[k] = {"p99": float(np.quantile(err, 0.99)), "weights": [round(float(x), 4) for x in w]}
    value = max(v["p99"] for v in per.values())
    return GateResult("spectral_tone", value >= TONE_GATE, value, TONE_GATE, per)


def implied_block_chroma(cfa, out, floor: float = 0.01) -> np.ndarray:
    """(n, 2) chroma of each 2x2 block's implied colour response v/out."""
    h, w = (cfa.v.shape[0] // 2) * 2, (cfa.v.shape[1] // 2) * 2
    v, o = cfa.v[:h, :w], out[:h, :w]
    ok = (v > floor) & (o > floor) & (o < 0.999) & ~cfa.clipped[:h, :w]
    c = np.where(ok, v / np.where(ok, o, 1), np.nan)
    blocks = c.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, -1)
    pat = np.asarray(cfa.pattern).reshape(4)
    rgb = np.stack([blocks[pat == 0].mean(0), blocks[pat == 1].mean(0), blocks[pat == 2].mean(0)], 1)
    rgb = rgb[np.isfinite(rgb).all(1)]
    s = rgb.sum(1, keepdims=True)
    return rgb[:, :2] / s


def gate_feasible() -> GateResult:
    from ..cfa import load_dump
    from ..rust import rust_modes
    from ..spectral import solid
    crops = sorted((DATA / "crops").glob("*/*_v.npy"))
    cfas = [load_dump(p.parent, p.name.removesuffix("_v.npy")) for p in crops]
    outs = rust_modes(cfas)
    per, out_n, tot = {}, 0, 0
    for p, cfa, o in zip(crops, cfas, outs):
        ch = implied_block_chroma(cfa, o["rust_pixel_local"])
        light = solid.light_from_neutral(cfa.neutral)
        outside = int((solid.hull(light).find_simplex(ch) < 0).sum())
        per[p.parent.name] = {"light": light, "blocks": len(ch), "outside_share": outside / max(len(ch), 1)}
        out_n += outside; tot += len(ch)
    value = out_n / max(tot, 1)
    return GateResult("spectral_feasible", value >= FEASIBLE_GATE, value, FEASIBLE_GATE, per)
