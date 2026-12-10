"""Idea 1 (revision 1): Quantum photon-thinning inversion with signal-preserving
structural variance.

Revision 1 separates noise-dominated flat regions (tight prior floor cv_min)
from signal-dominated structure (var_tot > var_noise, boosted by sig_boost so
high-frequency 256^2 zone-plate rings are never attenuated) while keeping B's
RATIO_TRUST protection on very weak channels."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..carrier import RATIO_TRUST, from_products, ratios
from ..cfa import Cfa, carriers, colour_map, m_white
from ..compose import apply_clip_rule, compose, wb_gains
from ..noise import estimate_noise
from . import Idea, register
from .hdr_clip import tuned_b_products


def photon_method(cfa: Cfa, sig_boost: float = 8.0, cv_min: float = 0.02) -> np.ndarray:
    u, cur = tuned_b_products(cfa)
    big_c1, big_c2, l_b = from_products(cfa, u, *cur)
    base_out = compose(cfa, big_c1, big_c2, gains=wb_gains(cfa))

    ab = cfa.noise if cfa.noise is not None else estimate_noise(cfa)
    a, b = float(ab[0]), float(ab[1])
    if a <= 0.0 and b <= 0.0:
        return apply_clip_rule(cfa, base_out)

    c1, c2, dark = ratios(*cur)
    s1, s2 = carriers(cfa.pattern, u.shape)
    cm = colour_map(cfa.pattern, u.shape)
    g_wb = wb_gains(cfa)

    f_r = np.maximum(1.0 + c1 + c2, 0.0) / g_wb[0]
    f_g = np.maximum(1.0 - c1, 0.0) / g_wb[1]
    f_b = np.maximum(1.0 + c1 - c2, 0.0) / g_wb[2]
    kappa_sum = np.maximum(f_r + f_g + f_b, 1e-6)
    f_site = np.where(cm == 0, f_r, np.where(cm == 1, f_g, f_b))
    p_c = np.clip(f_site / kappa_sum, 0.0, 1.0)

    mu_raw = np.maximum(kappa_sum * cur[0], 0.0)
    s_b = np.maximum(kappa_sum * l_b, 0.0)
    mu_loc = uniform_filter(s_b, 3, mode="mirror")
    var_tot = uniform_filter((s_b - mu_loc) ** 2, 3, mode="mirror")
    p2_mean = np.maximum((f_r * f_r + f_g * f_g + f_b * f_b) / (3.0 * kappa_sum * kappa_sum), 0.05)
    var_noise = (a + b * (mu_raw / 3.0)) / p2_mean
    # Debiased structural variance boosted on real structure so Nyquist rings pass untouched
    var_struct = sig_boost * np.maximum(var_tot - var_noise, 0.0) + (cv_min * mu_raw) ** 2

    g_e = 1.0 / max(b, 1e-8)
    read_var = a * g_e * g_e
    n_obs = cfa.v * g_e
    mu_e = mu_raw * g_e
    vs_e = var_struct * (g_e * g_e)
    obs_var = p_c * np.maximum(mu_e, 0.0) + read_var
    gain = (p_c * vs_e) / (p_c * p_c * vs_e + obs_var + 1e-12)
    lam_post = mu_e + gain * (n_obs - p_c * mu_e)
    s_post_e = n_obs + (1.0 - p_c) * lam_post

    f_wb = 1.0 + c1 * s1 + c2 * s2
    t_wb = np.where(dark | (f_wb <= 0.0), 0.0, (f_wb * f_wb) / (f_wb * f_wb + RATIO_TRUST * RATIO_TRUST))
    l_wb_post = t_wb * ((s_post_e / g_e) / kappa_sum) + (1.0 - t_wb) * l_b

    w = cfa.weights / g_wb
    mono_factor = (w[0] * (1.0 + c1 + c2) + w[1] * (1.0 - c1) + w[2] * (1.0 + c1 - c2))
    out = l_wb_post * mono_factor / (cfa.weights.sum() * m_white(cfa))
    return apply_clip_rule(cfa, out)


def _bar(res: dict) -> tuple[bool, str]:
    noisy_keys = [k for k in res if isinstance(k, tuple) and k[1] is not None
                  and k[0] in ("red_light", "colour_edges", "zoneplate_colour")]
    gains = [res[k]["psnr"] - res[k]["psnr_of"]["rust_pixel_edge"] for k in noisy_keys]
    mean_gain = float(np.mean(gains)) if gains else float("nan")
    ok = np.isfinite(mean_gain) and mean_gain >= 0.5
    return ok, f"noisy home mean {mean_gain:+.2f} dB vs rust_pixel_edge (need >= +0.5)"


register(Idea(
    "photon",
    photon_method,
    home=("red_light", "colour_edges", "zoneplate_colour"),
    bar=_bar,
    base="rust_pixel_edge",
))
