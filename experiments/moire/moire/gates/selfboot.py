"""Gate 3: Self-bootstrapped internal scale learning via 4-phase re-mosaiced merge4."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..carrier import wb_domain
from ..cases import baseline, case
from ..cfa import Cfa, colour_map, load_dump, m_white
from ..compose import apply_clip_rule
from ..diffusion import diffusion_method
from ..metrics import psnr
from . import DATA, GateResult
from .kspace import green_quincunx_orientation

GAIN_DB_MIN = 0.50


def _merge4_rgb(cfa: Cfa) -> tuple[np.ndarray, np.ndarray]:
    h, w = cfa.v.shape
    by, bx = h // 2, w // 2
    p = cfa.pattern
    blk = cfa.v[: by * 2, : bx * 2].reshape(by, 2, bx, 2)
    r = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 0], axis=0)
    g = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 1], axis=0)
    b = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 2], axis=0)
    rgb = np.stack([r, g, b], axis=2)
    w_arr = cfa.weights
    m = (rgb @ w_arr) / (w_arr.sum() * m_white(cfa))
    return rgb, m


def _buckets(u: np.ndarray, pattern: np.ndarray, n_ang: int = 4) -> np.ndarray:
    cm = colour_map(pattern, u.shape)
    theta, coh = green_quincunx_orientation(u, pattern)
    ang_bin = np.floor(((theta + np.pi / 2) / np.pi) * n_ang).astype(int) % n_ang
    is_edge = (coh > 0.35).astype(int)
    sub = np.where(is_edge == 1, 1 + ang_bin, 0)
    return cm * (1 + n_ang) + sub


def _patches5(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pad = np.pad(u, 2, mode="reflect")
    win = sliding_window_view(pad, (5, 5)).reshape(-1, 25)
    scale = np.maximum(win.mean(axis=1, keepdims=True), 1e-4)
    return np.concatenate([win / scale, np.ones((win.shape[0], 1))], axis=1), scale[:, 0]


def fit_and_apply(cfa: Cfa, lam: float = 1e-2, n_ang: int = 4) -> np.ndarray:
    """Train closed-form ridge filter bank on 4-phase re-mosaiced merge4, apply at full res."""
    rgb2, m2 = _merge4_rgb(cfa)
    g_wb = cfa.neutral.max() / cfa.neutral
    n_b = 3 * (1 + n_ang)
    xtx = np.zeros((n_b, 26, 26), dtype=np.float64)
    xty = np.zeros((n_b, 26), dtype=np.float64)

    phases = [np.roll(np.roll(cfa.pattern, dy, axis=0), dx, axis=1) for dy in (0, 1) for dx in (0, 1)]
    rng = np.random.default_rng(0)
    for pat in phases:
        cm = colour_map(pat, m2.shape)
        v_syn = np.take_along_axis(rgb2, cm[..., None], 2)[..., 0].copy()
        if cfa.noise is not None and (cfa.noise[0] > 0 or cfa.noise[1] > 0):
            a, b = cfa.noise
            var_add = 0.75 * (a + b * np.maximum(v_syn, 0.0))
            v_syn = v_syn + rng.normal(size=v_syn.shape) * np.sqrt(np.maximum(var_add, 0.0))
        u_syn = v_syn * g_wb[cm]
        X, scale = _patches5(u_syn)
        y = m2.ravel() / scale
        bk = _buckets(u_syn, pat, n_ang).ravel()
        for k in range(n_b):
            sel = bk == k
            if sel.sum() < 8:
                continue
            Xk = X[sel]
            xtx[k] += Xk.T @ Xk
            xty[k] += Xk.T @ y[sel]

    reg = lam * np.eye(26)
    reg[-1, -1] = 1e-6
    W = np.zeros((n_b, 26))
    for k in range(n_b):
        if xtx[k, -1, -1] > 0:
            W[k] = np.linalg.solve(xtx[k] + reg, xty[k])
        else:
            W[k, 12] = 1.0

    u = wb_domain(cfa)
    X_full, scale_full = _patches5(u)
    bk_full = _buckets(u, cfa.pattern, n_ang).ravel()
    pred = np.einsum("ij,ij->i", X_full, W[bk_full]) * scale_full
    return apply_clip_rule(cfa, pred.reshape(u.shape))


def gate() -> GateResult:
    wins = 0
    syn_detail = {}
    for name in ("bricks", "colour_edges", "zoneplate_colour", "texture"):
        gains = []
        for iso in (None, 400):
            c = case(name, 0, iso, 256)
            t = np.minimum(c.truth, 1.0)
            out = np.minimum(fit_and_apply(c.cfa), 1.0)
            p_sb = psnr(out, t)
            p_b = psnr(np.minimum(baseline("B_diffusion", name, 0, iso, 256), 1.0), t)
            p_pl = psnr(np.minimum(baseline("rust_pixel_local", name, 0, iso, 256), 1.0), t)
            gains.append(p_sb - max(p_b, p_pl))
        mg = float(np.mean(gains))
        syn_detail[name] = round(mg, 3)
        if mg >= GAIN_DB_MIN:
            wins += 1

    real_gains = {}
    for stem in ("R0000486_windows", "R0000508_taillights", "R0000523_stripes"):
        pdir = DATA / "crops" / stem
        raw_stem = stem.split("_", 1)[0]
        cfa = load_dump(pdir, raw_stem)
        rgb2, m2 = _merge4_rgb(cfa)
        cm2 = colour_map(cfa.pattern, m2.shape)
        v2 = np.take_along_axis(rgb2, cm2[..., None], 2)[..., 0]
        cfa2 = Cfa(v2, cfa.pattern, cfa.neutral, v2 >= 1.0, cfa.weights, None)
        out_sb = np.minimum(fit_and_apply(cfa2), 1.0)
        out_b = np.minimum(diffusion_method(cfa2), 1.0)
        t2 = np.minimum(m2, 1.0)
        real_gains[stem] = round(psnr(out_sb, t2) - psnr(out_b, t2), 3)

    mean_real = float(np.mean(list(real_gains.values())))
    alive = wins >= 2 and mean_real >= 0.0
    return GateResult(
        idea="3_selfboot",
        alive=alive,
        value=float(wins),
        threshold=2.0,
        detail={"syn_gains_db": syn_detail, "real_4x_to_2x_vs_B_db": real_gains,
                "mean_real_db": round(mean_real, 3)},
    )
