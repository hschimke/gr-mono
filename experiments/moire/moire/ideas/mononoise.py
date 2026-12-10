"""Idea 8: give the preview a Monochrome sensor's noise.

A bare site collects rho times the photons of the colour sensor's fullest
channel, so at the same exposure its noise is var = a/rho^2 + b*L/rho
(gates/noise.py). The preview's own noise is predicted per site from the
mosaic's noise model and the pixel-local gains. Where it is noisier than a
Monochrome, a Wiener shrink toward a local low-pass removes the excess;
where it is cleaner, deterministic grain is added to make up the
difference. This bakes in noise reduction: if promoted, it needs a third
named exception in docs/design.md."""
from __future__ import annotations

import zlib

import numpy as np
from scipy.ndimage import gaussian_filter

from ..baselines import pixel_local_gains
from ..cfa import Cfa
from ..compose import apply_clip_rule
from ..gates.noise import mono_model
from ..noise import estimate_noise
from ..spectral import sensor, solid
from . import Idea, register

ADD_MIN = 1e-8   # excess variance below this adds no grain


def _base(cfa: Cfa, base: str) -> np.ndarray:
    if base.startswith("rust_"):
        from ..rust import rust_modes
        return rust_modes([cfa])[0][base]
    from ..registry import METHODS
    return METHODS[base](cfa)


def predicted_var(cfa: Cfa, ab) -> np.ndarray:
    a, b = ab
    k = pixel_local_gains(cfa)
    return (a + b * np.maximum(cfa.v, 0)) * k * k


def mononoise_method(cfa: Cfa, base: str = "rust_pixel_local", win: float = 2.0) -> np.ndarray:
    out = _base(cfa, base).astype(np.float64)
    ab = cfa.noise if cfa.noise is not None else estimate_noise(cfa)
    if ab[0] <= 0 and ab[1] <= 0:
        return out
    rho = sensor.photon_ratio(solid.light_spectrum(solid.light_from_neutral(cfa.neutral)))
    am, bm = mono_model(ab, rho)
    var_out = gaussian_filter(predicted_var(cfa, ab), win)
    var_mono = am + bm * np.maximum(gaussian_filter(out, win), 0)
    excess = var_out - var_mono
    low = gaussian_filter(out, win)
    d = out - low
    var_local = gaussian_filter(d * d, win)
    # Variance matching, not Wiener: in pure noise this leaves exactly the
    # Monochrome's variance (w^2 var_out = var_mono); where signal dominates
    # var_local, w stays near 1.
    w = np.sqrt(np.clip(1 - np.maximum(excess, 0) / np.maximum(var_local, 1e-12), 0, 1))
    res = low + w * d
    add = np.maximum(-excess, 0)
    if (add > ADD_MIN).any():
        rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(cfa.v).tobytes()))
        res = res + rng.normal(size=res.shape) * np.sqrt(np.where(add > ADD_MIN, add, 0))
    return apply_clip_rule(cfa, res)


def _bar(res: dict) -> tuple[bool, str]:
    noisy = [(s, iso) for (s, iso) in [k for k in res if isinstance(k, tuple)]
             if s == "grey_ramps" and iso is not None]
    why, ok = [], True
    for key in noisy:
        r = res[key]
        e = r["noise_curve_error"]
        base_e = min(v for v in r["extra_of"]["noise_curve_error"].values() if np.isfinite(v))
        best_psnr = max(r["psnr_of"].values())
        ok &= e <= 0.5 * base_e and r["psnr"] >= best_psnr
        why.append(f"iso {key[1]}: noise err {e:.3f} vs base {base_e:.3f}, psnr {r['psnr']:.2f} vs {best_psnr:.2f}")
    return ok and bool(noisy), "; ".join(why) or "no noisy case"


register(Idea("mononoise", mononoise_method, home=("grey_ramps",), bar=_bar,
              extra=("noise_curve_error",), real=False))
