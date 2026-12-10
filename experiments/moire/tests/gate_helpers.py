"""Small synthetic inputs for the gate and idea tests."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def texture(shape, seed=0, sigma=1.5):
    rng = np.random.default_rng(seed)
    t = gaussian_filter(rng.normal(size=shape), sigma)
    return 0.3 + 0.1 * t / t.std()


def synthetic_block_planes(seed=0, shape=(512, 768)):
    """Block planes of a textured neutral scene: all four positions equal."""
    t = texture(shape, seed)
    return np.stack([t, t, t, t]).astype(np.float64)


def radial_scale(plane, s):
    """The plane magnified by s about its centre."""
    h, w = plane.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    y, x = np.mgrid[0:h, 0:w].astype(float)
    return map_coordinates(plane, [cy + (y - cy) / s, cx + (x - cx) / s], order=3, mode="reflect")


def lamp_planes(chroma=(0.6, 0.3, 0.1), glow_blocks=12, shape=(256, 256), seed=0):
    """One clipped lamp core in the middle, a glow of constant chroma that
    decays over glow_blocks, on a dim grey background."""
    rng = np.random.default_rng(seed)
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    d = np.hypot(y - h / 2, x - w / 2)
    core = d < 6
    glow = 0.9 * np.exp(-(d - 6).clip(0) / glow_blocks * 0.5)
    c = np.array(chroma) / max(chroma)
    planes = np.stack([glow * c[0], glow * c[1], glow * c[1], glow * c[2]]) + 0.01
    planes += rng.normal(0, 0.0005, planes.shape)
    planes[:, core] = 1.05
    return planes, core


def two_colour_planes(shape=(128, 256), seed=0):
    t = texture(shape, seed)
    a, b = np.array([0.6, 0.3, 0.1]), np.array([0.1, 0.3, 0.6])
    c = np.where(np.arange(shape[1])[None, :, None] < shape[1] // 2, a, b)
    rgb = t[..., None] * c / c[..., 1:2]
    return np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]])


def two_material_step(col=33, shape=(64, 64), a=(0.6, 0.3, 0.1), b=(0.1, 0.3, 0.6), seed=0, with_truth=False):
    """Two flat-hued materials with a little shared luminance texture, the
    hue changing at column `col` (odd: inside a 2x2 block). Returns the
    noiseless mosaic and the truth label per site (1 right of the step)."""
    from moire.scenes import NEUTRAL, mosaic
    t = texture(shape, seed, sigma=3.0) / 0.3
    img = np.where((np.arange(shape[1]) >= col)[None, :, None], np.array(b), np.array(a)) * t[..., None]
    cfa, truth = mosaic(img, np.array([[0, 1], [1, 2]]), NEUTRAL, np.ones(3), None, 0)
    labels = np.broadcast_to(np.arange(shape[1]) >= col, shape).astype(int)
    return (cfa, labels, truth) if with_truth else (cfa, labels)
