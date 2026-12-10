"""Idea 3 (revision 1): Self-bootstrapped residual scale learning around B.

Instead of predicting the colour factor f = u/L from scratch (which smeared
rare colour edges and blew red_light), the 4-phase re-mosaiced merge4 ridge
bank predicts only the *residual correction* delta_f = f_true - f_B over B's
edge-aware colour factor, shrunk per bucket by how much B actually erred at
the 2x scale. Where B is already accurate (red_light, flat regions) or where
2x lacks high-frequency data (zoneplate), delta_f shrinks safely to 0."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..carrier import RATIO_TRUST, from_products, ratios
from ..cfa import Cfa, carriers, colour_map, m_white
from ..compose import apply_clip_rule, compose, wb_gains
from ..gates.kspace import green_quincunx_orientation
from ..gates.selfboot import _merge4_rgb
from . import Idea, register
from .hdr_clip import tuned_b_products

_FLIP5 = np.arange(25).reshape(5, 5)[:, ::-1].ravel()
_FLIP26 = np.concatenate([_FLIP5, [25]])


def _buckets_mirror_safe(u: np.ndarray, pattern: np.ndarray, n_ang: int = 4) -> np.ndarray:
    cm = colour_map(pattern, u.shape)
    theta, coh = green_quincunx_orientation(u, pattern)
    t_norm = ((theta + np.pi / 2) / np.pi) % 1.0
    ang_bin = np.minimum(np.floor(t_norm * n_ang).astype(int), n_ang - 1)
    is_edge = coh > 0.35
    sub = np.where(is_edge, 1 + ang_bin, 0)
    return cm * (1 + n_ang) + sub


def _flip_bucket(bk: np.ndarray, n_ang: int) -> np.ndarray:
    stride = 1 + n_ang
    cm = bk // stride
    sub = bk % stride
    sub_f = np.where(sub == 0, 0, 1 + (n_ang - sub))
    return cm * stride + sub_f


def _patches5(u: np.ndarray) -> np.ndarray:
    pad = np.pad(u, 2, mode="reflect")
    win = sliding_window_view(pad, (5, 5)).reshape(-1, 25)
    scale = np.maximum(win.mean(axis=1, keepdims=True), 1e-4)
    return np.concatenate([win / scale, np.ones((win.shape[0], 1))], axis=1)


def selfboot_method(cfa: Cfa, lam: float = 0.5, max_delta: float = 0.35) -> np.ndarray:
    u_full, cur = tuned_b_products(cfa)
    big_c1, big_c2, l_b = from_products(cfa, u_full, *cur)
    base_out = compose(cfa, big_c1, big_c2, gains=wb_gains(cfa))
    if min(cfa.v.shape) < 16:
        return apply_clip_rule(cfa, base_out)

    c1_b, c2_b, dark = ratios(*cur)
    s1_full, s2_full = carriers(cfa.pattern, u_full.shape)
    f_b_full = 1.0 + c1_b * s1_full + c2_b * s2_full

    rgb2, m2 = _merge4_rgb(cfa)
    g_wb = wb_gains(cfa)
    u2_r, u2_g, u2_b = rgb2[..., 0] * g_wb[0], rgb2[..., 1] * g_wb[1], rgb2[..., 2] * g_wb[2]
    l2_wb = np.maximum(0.25 * (u2_r + 2.0 * u2_g + u2_b), 1e-5)

    n_ang = 4
    n_b = 3 * (1 + n_ang)
    xtx = np.zeros((n_b, 26, 26), dtype=np.float64)
    xty = np.zeros((n_b, 26), dtype=np.float64)

    phases = [np.roll(np.roll(cfa.pattern, dy, axis=0), dx, axis=1) for dy in (0, 1) for dx in (0, 1)]
    valid2 = (l2_wb > 1e-2) & (rgb2.max(axis=2) < 0.99)
    for pat in phases:
        cm = colour_map(pat, m2.shape)
        v_syn = np.take_along_axis(rgb2, cm[..., None], 2)[..., 0]
        cfa2 = Cfa(v_syn, pat, cfa.neutral, v_syn >= 1.0, cfa.weights, None)
        u_syn, cur2 = tuned_b_products(cfa2)
        c1_2, c2_2, _ = ratios(*cur2)
        s1_2, s2_2 = carriers(pat, u_syn.shape)
        f_b_2 = 1.0 + c1_2 * s1_2 + c2_2 * s2_2
        f_true = np.clip(u_syn / l2_wb, 0.0, 3.0)
        # Residual target: only where B's colour factor was trustworthy (f_b_2 > 0.35)
        delta_f = np.clip(f_true - f_b_2, -max_delta, max_delta).ravel()
        X = _patches5(u_syn)
        bk = _buckets_mirror_safe(u_syn, pat, n_ang).ravel()
        vm = (valid2 & (f_b_2 > 0.35)).ravel()
        Xf = X[:, _FLIP26]
        bkf = _flip_bucket(bk, n_ang)
        for k in range(n_b):
            s1 = vm & (bk == k)
            s2 = vm & (bkf == k)
            if s1.any():
                Xk = X[s1]
                xtx[k] += Xk.T @ Xk
                xty[k] += Xk.T @ delta_f[s1]
            if s2.any():
                Xk = Xf[s2]
                xtx[k] += Xk.T @ Xk
                xty[k] += Xk.T @ delta_f[s2]

    # Analytic noise + shrinkage regularisation toward delta_f = 0 (B)
    noise_reg = 0.0
    if cfa.noise is not None and (cfa.noise[0] > 0 or cfa.noise[1] > 0):
        a, b = cfa.noise
        mean_l = max(float(np.mean(l2_wb)), 1e-2)
        noise_reg = 4.0 * (a + b * mean_l) / (mean_l * mean_l)
    reg = (lam + noise_reg) * np.eye(26)

    W = np.zeros((n_b, 26))
    for k in range(n_b):
        if xtx[k, -1, -1] > 32.0:
            W[k] = np.linalg.solve(xtx[k] + reg, xty[k])

    X_full = _patches5(u_full)
    bk_full = _buckets_mirror_safe(u_full, cfa.pattern, n_ang).ravel()
    df_hat = np.einsum("ij,ij->i", X_full, W[bk_full]).reshape(u_full.shape)
    # Apply correction only where B's colour factor is trustworthy and not dark
    trust_gate = np.where(dark | (f_b_full < 0.35), 0.0, 1.0)
    f_hat = np.clip(f_b_full + trust_gate * np.clip(df_hat, -max_delta, max_delta), 0.0, 3.0)

    l_mul = u_full / np.where(np.abs(f_hat) < 1e-3, 1e-3, f_hat)
    t = np.where(dark | (f_hat <= 0.0), 0.0, (f_hat * f_hat) / (f_hat * f_hat + RATIO_TRUST * RATIO_TRUST))
    l_est = t * l_mul + (1.0 - t) * l_b

    w = cfa.weights / g_wb
    mono_factor = (w[0] * (1.0 + c1_b + c2_b) + w[1] * (1.0 - c1_b) + w[2] * (1.0 + c1_b - c2_b))
    out = l_est * mono_factor / (cfa.weights.sum() * m_white(cfa))
    return apply_clip_rule(cfa, out)


def _bar(res: dict) -> tuple[bool, str]:
    homes = ("bricks", "facade", "colour_edges", "text_on_colour")
    gains = [res[s]["psnr"] - res[s]["best_base"] for s in homes if s in res]
    mean_gain = float(np.mean(gains)) if gains else float("nan")
    ok = np.isfinite(mean_gain) and mean_gain >= 0.5
    return ok, f"home mean {mean_gain:+.2f} dB vs best base (need >= +0.5)"


register(Idea(
    "selfboot",
    selfboot_method,
    home=("bricks", "facade", "colour_edges", "text_on_colour"),
    bar=_bar,
    base="rust_pixel_edge",
))
