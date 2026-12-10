"""Spectral scenes, registered as cases on import (only those the surviving
ideas use: see the plan ledger).

- patch_chart: 24 saturated and 6 neutral patches (masks "saturated",
  "neutral"), for spectral tone.
- grey_ramps: three neutral ramps 0.02-0.9, for Monochrome noise.
- materials: 8 materials with Voronoi borders, fine brightness texture in
  each, one slow-gradient quadrant (mask "gradient"), for the palette idea.
- s_zoneplate_colour, s_colour_edges, s_red_light: the RGB sentinels lifted
  to spectra under D65, so ideas that change the tone target are judged
  against a spectral truth on their sentinels too."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .. import scenes as rgb_scenes
from ..cases import Case, noise_seed, register
from . import render, sensor

D65 = sensor.LIGHTS["d65"]
NB = 8


def _bump_weights(rng, saturated: bool) -> np.ndarray:
    """A smooth reflectance: one or two bumps, high contrast when saturated."""
    w = np.full(NB, rng.uniform(0.02, 0.08) if saturated else 0.0)
    for _ in range(rng.integers(1, 3)):
        c = rng.uniform(0, NB - 1)
        w += rng.uniform(0.6, 0.95) * np.exp(-0.5 * ((np.arange(NB) - c) / rng.uniform(0.5, 1.2)) ** 2)
    return np.clip(w, 0, 0.95)


def patch_chart(seed: int, iso, n: int) -> Case:
    rng = np.random.default_rng(500 + seed)
    rows, cols = 5, 6
    img = np.zeros((n, n, NB))
    sat = np.zeros((n, n), bool); neu = np.zeros((n, n), bool)
    ph, pw = n // rows, n // cols
    greys = np.geomspace(0.05, 0.9, 6)
    k = 0
    for r in range(rows):
        for c in range(cols):
            y0, x0 = r * ph, c * pw
            if r == rows - 1:
                w, m = np.full(NB, greys[c]), neu
            else:
                w, m = _bump_weights(rng, True), sat
            img[y0:y0 + ph, x0:x0 + pw] = w
            m[y0 + 3:y0 + ph - 3, x0 + 3:x0 + pw - 3] = True
            k += 1
    img[rows * ph:] = 0.2; img[:, cols * pw:] = 0.2
    return render.spectral_case(img, D65, iso=iso, seed=noise_seed(seed), masks={"saturated": sat, "neutral": neu})


def grey_ramps(seed: int, iso, n: int) -> Case:
    x = np.linspace(0.02, 0.9, n)
    lv = np.tile(x, (n, 1))
    band = (np.arange(n) * 3 // n)[:, None]
    lv = np.where(band == 1, lv[:, ::-1], lv)   # middle ramp runs the other way
    img = np.repeat(lv[..., None], NB, axis=2)
    return render.spectral_case(img, D65, iso=iso, seed=noise_seed(seed))


def materials(seed: int, iso, n: int) -> Case:
    rng = np.random.default_rng(700 + seed)
    pal = [_bump_weights(rng, True) for _ in range(8)]
    pts = rng.uniform(0, n, (8, 2))
    y, x = np.mgrid[0:n, 0:n]
    lab = np.argmin((y[..., None] - pts[:, 0]) ** 2 + (x[..., None] - pts[:, 1]) ** 2, axis=2)
    tex = gaussian_filter(rng.normal(size=(n, n)), 0.7)
    bright = np.clip(0.75 + 0.2 * tex / tex.std(), 0.2, 1.0)
    img = np.stack(pal)[lab] * bright[..., None]
    grad = (y >= n // 2) & (x >= n // 2)
    t = ((x - n // 2) / max(n // 2, 1))[..., None]
    g0, g1 = pal[0], pal[1]
    img = np.where(grad[..., None], ((1 - t) * g0 + t * g1) * bright[..., None], img)
    return render.spectral_case(img, D65, iso=iso, seed=noise_seed(seed), masks={"gradient": grad})


def _lifted(name: str):
    def make(seed: int, iso, n: int) -> Case:
        rgb = rgb_scenes.SCENES[name](seed)
        o = (rgb.shape[0] - n) // 2
        cam = rgb[o:o + n, o:o + n]
        wb = cam / rgb_scenes.NEUTRAL       # scene colour, white-balanced
        return render.spectral_case(render.lift(wb), D65, iso=iso, seed=noise_seed(seed))
    return make


register("patch_chart", patch_chart)
register("grey_ramps", grey_ramps)
register("materials", materials)
for _n in ("zoneplate_colour", "colour_edges", "red_light"):
    register(f"s_{_n}", _lifted(_n))

SPECTRAL_SENTINELS = ("s_zoneplate_colour", "s_colour_edges", "s_red_light")
# Scenes whose truth is the spectral Monochrome, not equal-weight R+G+B.
SPECTRAL_SCENES = ("patch_chart", "grey_ramps", "materials", *SPECTRAL_SENTINELS)
