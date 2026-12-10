"""Gate 1: Quantum photon-thinning (Gamma-Poisson conjugacy in real electrons)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..cases import case
from ..cfa import colour_map, m_white
from ..metrics import psnr
from ..scenes import SCENES
from . import GateResult

GAIN_DB_MIN = 0.30
CLEAN_DROP_MAX = 0.05


def gamma_poisson_estimate(n_obs: np.ndarray, p_c: np.ndarray, mu: np.ndarray,
                           var_struct: np.ndarray, read_var: float = 0.0) -> np.ndarray:
    """Exact Gamma-Poisson posterior mean E[N_mono | N_obs] in electron units
    (with exact read-noise variance extension, zero division by p_c):
        lam_post = mu + (p_c * var_struct) / (p_c^2 * var_struct + p_c * mu + read_var) * (n_obs - p_c * mu)
        N_mono   = n_obs + (1 - p_c) * lam_post
    Identically equals n_obs + (1 - p_c) * (alpha + n_obs) / (beta + p_c) when read_var == 0."""
    mu_pos = np.maximum(mu, 0.0)
    vs = np.maximum(var_struct, 0.0)
    denom = p_c * p_c * vs + p_c * mu_pos + read_var + 1e-12
    gain = (p_c * vs) / denom
    lam_post = mu + gain * (n_obs - p_c * mu)
    return n_obs + (1.0 - p_c) * lam_post


def _oracle_eval(scene_name: str, iso: float | None, n: int = 128) -> dict[str, float]:
    c = case(scene_name, 0, iso, n)
    rgb_full = SCENES[scene_name](0)
    o = (rgb_full.shape[0] - n) // 2
    rgb = rgb_full[o:o + n, o:o + n]
    t = np.minimum(c.truth, 1.0)
    cm = colour_map(c.cfa.pattern, c.cfa.v.shape)
    mw = m_white(c.cfa)
    mono_sum = np.maximum(rgb.sum(axis=2), 1e-6)
    p_c = np.clip(np.take_along_axis(rgb, cm[..., None], 2)[..., 0] / mono_sum, 1e-4, 1.0)
    mu_sum = uniform_filter(mono_sum, 3)
    var_sum = np.maximum(uniform_filter((mono_sum - mu_sum) ** 2, 3), 1e-8)

    mul = np.minimum((c.cfa.v / p_c) / (3.0 * mw), 1.0)
    f = 3.0 * p_c
    trust = (f * f) / (f * f + 0.2 * 0.2)
    add = (c.cfa.v + (1.0 - p_c) * mu_sum) / (3.0 * mw)
    fixed = np.minimum(trust * mul + (1.0 - trust) * add, 1.0)
    if iso is None:
        gp = mul
    else:
        g = float(iso)
        gp_e = gamma_poisson_estimate(c.cfa.v * g, p_c, mu_sum * g, var_sum * (g * g), read_var=9.0)
        gp = np.minimum((gp_e / g) / (3.0 * mw), 1.0)
    return {"mul": psnr(mul, t), "fixed": psnr(fixed, t), "gp": psnr(gp, t)}


def gate() -> GateResult:
    rl = _oracle_eval("red_light", 400)
    zp = _oracle_eval("zoneplate_colour", None)
    gain = rl["gp"] - max(rl["mul"], rl["fixed"])
    zp_drop = zp["mul"] - zp["gp"]
    alive = gain >= GAIN_DB_MIN and zp_drop <= CLEAN_DROP_MAX
    return GateResult(
        idea="1_photon",
        alive=alive,
        value=float(gain),
        threshold=GAIN_DB_MIN,
        detail={"red_light_400": rl, "zoneplate_clean": zp, "zp_drop_db": float(zp_drop)},
    )
