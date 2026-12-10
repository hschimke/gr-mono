"""The object-colour solid: which camera chromaticities real surfaces can
give under a light. Built from optimal colours (reflectance 0 or 1 with at
most two transitions), whose chromaticities bound every reflectance in
[0, 1]."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import Delaunay

from . import sensor

TEMPS = range(2500, 7501, 250)
NARROW = ("sodium", "led_white", "led_red")


def light_spectrum(key: str) -> np.ndarray:
    if key.startswith("bb"):
        return sensor.blackbody(float(key[2:]))
    return sensor.LIGHTS[key]


def optimal_colours() -> np.ndarray:
    """(n, 31) band-pass and band-stop 0/1 reflectances."""
    n = sensor.WL.size
    out = []
    for i in range(n):
        for j in range(i + 1, n + 1):
            r = np.zeros(n); r[i:j] = 1
            out.append(r)
            if 0 < i or j < n:
                out.append(1 - r)
    return np.array(out)


def chroma(rgb: np.ndarray) -> np.ndarray:
    s = rgb.sum(-1, keepdims=True)
    return (rgb / np.where(s > 0, s, 1))[..., :2]


def _hull(light_key_or_spec) -> Delaunay:
    light = light_spectrum(light_key_or_spec) if isinstance(light_key_or_spec, str) else light_key_or_spec
    rgb = sensor.response(optimal_colours(), light)[:, :3]
    pts = chroma(rgb[rgb.sum(1) > 1e-9])
    return Delaunay(pts)


@lru_cache(maxsize=64)
def _hull_cached(key: str) -> Delaunay:
    return _hull(key)


def hull(light) -> Delaunay:
    return _hull_cached(light) if isinstance(light, str) else _hull(light)


def light_from_neutral(neutral) -> str:
    """The blackbody (2500-7500 K, 250 K steps) or narrowband light whose
    white balance is nearest in log chroma."""
    n = np.log(np.asarray(neutral, float) / max(neutral))
    best, key = np.inf, None
    for k in [f"bb{t}" for t in TEMPS] + list(NARROW):
        d = np.abs(np.log(sensor.neutral(light_spectrum(k))) - n).sum()
        if d < best:
            best, key = d, k
    return key
