"""Render spectral scenes through the synthetic camera and a Monochrome.

Scenes are images of the 8 basis weights (reflectance = weights @ basis).
The camera is linear in the weights, so each light reduces to an (8, 4)
matrix and nothing is held at 31 bands."""
from __future__ import annotations

import numpy as np

from ..cases import Case
from ..scenes import mosaic
from . import sensor

RGGB = np.array([[0, 1], [1, 2]])
READ_E = 3.0  # read noise in electrons, as scenes.mosaic uses


def light_matrix(light) -> np.ndarray:
    """(8, 4): basis weights to R, G, B, Monochrome, as sensor.response scales them."""
    return sensor.response(sensor.basis(), light)


def _primaries(light) -> np.ndarray:
    """(3, 8): smooth, non-negative weights for a red, green and blue surface;
    each row sums to at most 1, so their mixtures stay reflectances."""
    P = np.zeros((3, 8))
    P[0, 5:] = 1.0     # long wavelengths
    P[1, 3:5] = 1.0    # middle
    P[2, :3] = 1.0     # short
    return P


def lift(rgb_wb: np.ndarray, light=None) -> np.ndarray:
    """White-balanced scene RGB to basis weights under `light` (D65 by default):
    a mixture of three smooth primaries chosen to reproduce the RGB exactly,
    clipped below at 0. Values above 1 are kept (emissive, e.g. lamps)."""
    light = sensor.LIGHTS["d65"] if light is None else light
    P = _primaries(light)
    C = (P @ light_matrix(light))[:, :3] / sensor.neutral(light)  # (3 primaries, 3 wb channels)
    mix = np.asarray(rgb_wb) @ np.linalg.inv(C)
    return np.maximum(mix, 0) @ P


def spectral_case(weights_img: np.ndarray, light, *, iso, seed, masks=None) -> Case:
    """A Case from an (n, n, 8) weights image (already at photosite size).

    truth is the Monochrome's response scaled so white reads 1, which is also
    merge 4's white: a grey's truth equals merge 4's value exactly. mono_noisy
    is a Monochrome capture at the same exposure: rho times the photons,
    the same read noise, rescaled to the same output."""
    M = light_matrix(light)
    resp = np.asarray(weights_img) @ M
    rgb, mono = resp[..., :3], resp[..., 3]
    rho = sensor.photon_ratio(light)
    n = sensor.neutral(light)
    cfa, _ = mosaic(rgb, RGGB, n, np.ones(3), iso, seed)
    truth = mono / rho
    noisy = None
    if iso is not None:
        rng = np.random.default_rng(seed + 7919)
        g = float(iso)
        noisy = (rng.poisson(np.maximum(mono, 0) * g) + rng.normal(0, READ_E, mono.shape)) / g / rho
    return Case(cfa, truth, masks or {}, noisy)
