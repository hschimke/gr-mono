"""Gate 4: Fisher-Rao spherical geometry (S^2_+) vs Euclidean ratio diffusion."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..cases import case
from ..cfa import colour_map
from ..diffusion import conductance, diffuse
from ..scenes import SCENES
from . import GateResult

IMPROVE_MIN = 0.10


def spherical_diffuse(q: np.ndarray, iters: int = 8, kappa: float = 0.15, dt: float = 0.2) -> np.ndarray:
    """Explicit geodesic Perona-Malik diffusion on S^2_+ (shape (3, H, W))."""
    out = q.astype(np.float64).copy()
    out = np.maximum(out, 0.0)
    out /= np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-12)
    for _ in range(iters):
        dx = np.arccos(np.clip((out[:, :, 1:] * out[:, :, :-1]).sum(axis=0), -1.0, 1.0))
        dy = np.arccos(np.clip((out[:, 1:, :] * out[:, :-1, :]).sum(axis=0), -1.0, 1.0))
        gx = 1.0 / (1.0 + (dx / kappa) ** 2)
        gy = 1.0 / (1.0 + (dy / kappa) ** 2)
        fx = gx[None] * (out[:, :, 1:] - out[:, :, :-1])
        fy = gy[None] * (out[:, 1:, :] - out[:, :-1, :])
        d = np.zeros_like(out)
        d[:, :, :-1] += fx; d[:, :, 1:] -= fx
        d[:, :-1, :] += fy; d[:, 1:, :] -= fy
        d -= (d * out).sum(axis=0, keepdims=True) * out
        out = np.maximum(out + dt * d, 0.0)
        out /= np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-12)
    return out


def _eval_scene(name: str, iso: float = 400, n: int = 128) -> dict[str, float]:
    c = case(name, 0, iso, n)
    rgbf = SCENES[name](0)
    o = (rgbf.shape[0] - n) // 2
    rgb = rgbf[o:o + n, o:o + n]
    cm = colour_map(c.cfa.pattern, c.cfa.v.shape)
    ch = []
    for k in (0, 1, 2):
        mk = (cm == k).astype(float)
        num = uniform_filter(np.where(cm == k, c.cfa.v, 0.0), 3)
        den = np.maximum(uniform_filter(mk, 3), 1e-6)
        ch.append(num / den)
    raw3 = np.stack(ch, axis=0)
    tsum = np.maximum(rgb.sum(axis=2), 1e-6)
    t_chrom = np.moveaxis(rgb / tsum[..., None], 2, 0)

    esum = np.maximum(raw3.sum(axis=0), 1e-4)
    er = np.clip(raw3 / esum[None], 0.0, 1.0)
    g_e, _ = conductance(er[0], er[2])
    e_diff = np.stack(diffuse([er[0], er[1], er[2]], g_e, 8), axis=0)
    e_diff = np.maximum(e_diff, 0.0)
    e_diff /= np.maximum(e_diff.sum(axis=0, keepdims=True), 1e-6)

    psi = np.sqrt(np.maximum(raw3, 0.0))
    q0 = psi / np.maximum(np.linalg.norm(psi, axis=0, keepdims=True), 1e-6)
    q_diff = spherical_diffuse(q0, iters=8, kappa=0.15)
    s_chrom = q_diff * q_diff

    sat = (rgb.min(axis=2) / np.maximum(rgb.max(axis=2), 1e-6)) < 0.25
    sat &= (tsum > 0.05)
    err_e = float(np.sqrt(np.mean(((e_diff - t_chrom) ** 2)[:, sat])))
    err_s = float(np.sqrt(np.mean(((s_chrom - t_chrom) ** 2)[:, sat])))
    return {"err_euclid": err_e, "err_sphere": err_s, "improve": (err_e - err_s) / max(err_e, 1e-12)}


def gate() -> GateResult:
    rl = _eval_scene("red_light", 400, n=256)
    ce = _eval_scene("colour_edges", 400, n=256)
    imp = rl["improve"]
    return GateResult(
        idea="4_fisherrao",
        alive=imp >= IMPROVE_MIN,
        value=float(imp),
        threshold=IMPROVE_MIN,
        detail={"red_light": rl, "colour_edges": ce},
    )
