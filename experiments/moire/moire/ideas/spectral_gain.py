"""Idea 4a: tone from the Monochrome's own spectral response.

merge 4 and every mode built on it weigh R, G and B equally. A bare
silicon sensor doesn't. This keeps the base mode's detail and corrects its
tone by a smooth per-block factor: the block's colour (smoothed over
`sigma` blocks) through the light's fitted Monochrome weights
(spectral/weights.py), over the same colour through equal weights, both
normalised so a grey's factor is exactly 1."""
from __future__ import annotations

import numpy as np

from ..baselines import _blocks, _unblock, gauss_blur
from ..cfa import Cfa
from ..compose import apply_clip_rule
from ..spectral import sensor, weights
from ..spectral import solid
from . import Idea, register
from .mononoise import _base

FLOOR = 0.002
SNR_K = 3.0   # the factor is trusted fully once colour signal is this many noise sigmas


def cosited(vb: np.ndarray) -> np.ndarray:
    """Each 2x2 position's block plane moved to the block centre (linear
    interpolation): R and B sit at opposite corners, so on a gradient their
    raw block values describe different points."""
    from scipy.ndimage import shift
    out = np.empty_like(vb)
    for p in range(4):
        dy, dx = p // 2, p % 2
        out[p] = shift(vb[p], ((dy - 0.5) * 0.5, (dx - 0.5) * 0.5), order=1, mode="nearest")
    return out


def tone_factor(cfa: Cfa, sigma: float) -> np.ndarray:
    vb = cosited(_blocks(cfa.v))
    pat = np.asarray(cfa.pattern).reshape(4)
    ok = (~_blocks(cfa.clipped).any(axis=0)).astype(float)
    rgb = np.stack([gauss_blur(vb[pat == c].mean(0) * ok, sigma) for c in range(3)], -1)
    w = weights.mono_weights(solid.light_from_neutral(cfa.neutral))
    n = np.asarray(cfa.neutral, float) / max(cfa.neutral)
    num = (rgb @ w) / (n @ w)
    den = rgb.sum(-1) / n.sum()
    f = np.where((den > FLOOR) & (num > 0), num / np.where(den > FLOOR, den, 1), 1.0)
    # Fade toward 1 where the smoothed colour is mostly noise: the factor is
    # a ratio, so noise in the colour biases it.
    from ..noise import estimate_noise
    a, b = cfa.noise if cfa.noise is not None else estimate_noise(cfa)
    level = np.maximum(rgb.mean(-1), 0)
    n_eff = 4 * 4 * np.pi * sigma ** 2            # sites under the Gaussian
    sd = np.sqrt((a + b * level) / n_eff)
    rel_sd = SNR_K * sd / np.maximum(level, 1e-12)   # the factor's noise, roughly
    dev2 = (f - 1) ** 2
    f = 1 + (f - 1) * dev2 / (dev2 + rel_sd ** 2 + 1e-30)
    return _smooth_up(f, cfa.v.shape)


def _smooth_up(f: np.ndarray, shape) -> np.ndarray:
    """(by, bx) -> (H, W), bilinear between block centres: repetition would
    put a step on every block edge, i.e. a grid."""
    from scipy.ndimage import map_coordinates
    h, w = shape
    yy = (np.arange(h) - 0.5) / 2
    xx = (np.arange(w) - 0.5) / 2
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return map_coordinates(f, [Y, X], order=1, mode="nearest")


def tone_method(cfa: Cfa, sigma: float = 1.5, base: str = "rust_pixel_local") -> np.ndarray:
    out = _base(cfa, base).astype(np.float64)
    return apply_clip_rule(cfa, out * tone_factor(cfa, sigma))


def _bar(res: dict) -> tuple[bool, str]:
    r = res["patch_chart"]
    sat = r["tone_error:saturated"]; sat_base = r["tone_error:saturated_base"]
    # "Neutrals unchanged": against the base this setting wraps, not the best
    # of all bases (at gain 400 that is bilinear's noise smoothing).
    neu = r["tone_error:neutral"]; neu_ref = r["tone_error:neutral_of"][r["ref_base"]]
    ok = sat < sat_base and abs(neu - neu_ref) < 0.001
    return ok, f"saturated tone {sat:.4f} vs best base {sat_base:.4f}; neutral {neu:.4f} vs {neu_ref:.4f}"


from ..spectral.scenes import SPECTRAL_SENTINELS  # noqa: E402

register(Idea("spectral", tone_method, home=("patch_chart",), bar=_bar,
              extra=("tone_error:saturated", "tone_error:neutral"), sentinels=SPECTRAL_SENTINELS,
              changes_tone=True))
