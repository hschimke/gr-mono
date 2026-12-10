"""Fitted Monochrome weights: for a light, the R, G, B weighting that best
predicts the bare silicon response.

Why weights and not a per-colour table: with a linear (smoothness) prior
on reflectance, the best estimate of the Monochrome value is linear in
R, G, B, so a fixed weighting per light is all the prior can give. Only
the reflectance bounds [0, 1] add more, and they need absolute reflectance,
which a photograph doesn't record (the midpoint table built first swung
grey's factor from 1.26 to 1.95 with the brightness it was solved at).

The fit uses random 31-band spectra smoothed with a Gaussian of random
width: a different generator from the scenes' 8-band bumps, so the
benchmark doesn't grade the fit on its own prior."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..cache import cached
from . import sensor, solid


def _spectra(n: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0, 1, (n, sensor.WL.size))
    widths = rng.uniform(0.7, 4.0, n)
    out = np.empty_like(raw)
    for i, (r, w) in enumerate(zip(raw, widths)):
        s = gaussian_filter1d(r, w, mode="nearest")
        s = (s - s.min()) / max(s.max() - s.min(), 1e-9)
        out[i] = np.clip(rng.uniform(0, 0.3) + rng.uniform(0.3, 0.7) * s, 0, 1)
    return out


def _fit(light_key: str) -> np.ndarray:
    L = solid.light_spectrum(light_key)
    r = sensor.response(_spectra(), L)
    w, *_ = np.linalg.lstsq(r[:, :3] / r[:, 3:4], np.ones(len(r)), rcond=None)  # relative error
    return w


def mono_weights(light_key: str) -> np.ndarray:
    """(3,) weights on R, G, B (G the average of the two greens), in units
    where they give the Monochrome response with white's max channel = 1."""
    return cached(("mono_weights", light_key), lambda: _fit(light_key))
