"""Synthetic ground-truth scenes, rendered at 4x and box-downsampled to model
the photosite aperture (the GR IV has no anti-aliasing filter)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cfa import Cfa, colour_map

N = 512
SS = 4
NEUTRAL = np.array([0.48, 1.0, 0.65])  # typical daylight AsShotNeutral


def _down(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img.reshape(h // SS, SS, w // SS, SS, *img.shape[2:]).mean(axis=(1, 3))


def _grid():
    n = N * SS
    y, x = np.mgrid[0:n, 0:n] / SS  # in output photosites
    return y, x


def _cam(rgb_linear: np.ndarray) -> np.ndarray:
    """Scene colour (white-balanced) to camera raw units: multiply by neutral."""
    return rgb_linear * NEUTRAL


def _hue(t):
    """Saturated colour wheel, t in [0, 1)."""
    k = (t[..., None] * 6 + np.array([0, 4, 2])) % 6
    return np.clip(np.minimum(k, 4 - k), 0, 1) * 0.85 + 0.05


def zoneplate_colour(seed: int) -> np.ndarray:
    y, x = _grid()
    cy = cx = N / 2
    r2 = (y - cy) ** 2 + (x - cx) ** 2
    # local frequency = r * k / pi cycles/px; reaches 0.5 at r = N/2 * 0.95
    k = np.pi * 0.5 / (N / 2 * 0.95)
    lum = 0.5 + 0.4 * np.cos(k * r2 + seed)
    col = _hue((x / N + 0.1 * seed) % 1)
    return _down(_cam(lum[..., None] * col))


def _text_layer(seed: int, n: int) -> np.ndarray:
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    words = ["R0000508", "GR IV mono", "detail", "MOIRE 42", "kalman", "xyz 7341"]
    y, i = 4 * SS, 0
    sizes = (5, 6, 7, 9, 12, 16)
    while y < n - 8 * SS:
        size = sizes[i % len(sizes)]
        font = ImageFont.load_default(size=size * SS)
        x = -int(rng.integers(0, 40)) * SS
        d.text((x, y), " ".join(rng.permutation(words * 3)), fill=255, font=font)
        y += int(size * 1.4 + 3) * SS
        i += 1
    return np.asarray(img, float) / 255


def text_on_colour(seed: int) -> np.ndarray:
    n = N * SS
    y, x = _grid()
    bg = _hue(((x // 128) * 0.27 + (y // 128) * 0.13 + 0.05 * seed) % 1)
    t = _text_layer(seed, n)[..., None]
    fg = np.where(((x // 128 + y // 128) % 2 == 0)[..., None], 0.05, 0.9)
    return _down(_cam(bg * (1 - t) + fg * t))


def colour_edges(seed: int) -> np.ndarray:
    y, x = _grid()
    rng = np.random.default_rng(seed)
    out = np.zeros((N * SS, N * SS, 3))
    for q, ang in enumerate((0, 7, 30, 45)):
        qy, qx = divmod(q, 2)
        a, b = _hue(np.array(rng.random())), _hue(np.array(rng.random()))
        a, b = a * rng.uniform(0.3, 1), b * rng.uniform(0.3, 1)
        th = np.deg2rad(ang)
        cy, cx = (qy + 0.5) * N / 2, (qx + 0.5) * N / 2
        side = (x - cx) * np.cos(th) + (y - cy) * np.sin(th) > 0
        m = ((y >= qy * N / 2) & (y < (qy + 1) * N / 2) & (x >= qx * N / 2) & (x < (qx + 1) * N / 2))
        out[m] = np.where(side[m][:, None], a, b)
    return _down(_cam(out))


def red_light(seed: int) -> np.ndarray:
    y, x = _grid()
    rng = np.random.default_rng(seed)
    out = np.full((N * SS, N * SS, 3), 0.02)
    for _ in range(5):
        cy, cx = rng.uniform(60, N - 60, 2)
        d = np.hypot(y - cy, x - cx)
        glow = 0.6 * np.exp(-d / 6) + 1.1 * (d < 1.5)
        col = np.array([1.0, rng.uniform(0.05, 0.4), rng.uniform(0.0, 0.15)])
        out += glow[..., None] * col
    return np.clip(_down(_cam(out)), 0, 1.2)


def texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(N)
    fr = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    spec = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) / np.maximum(fr, 1 / N) ** 0.8
    lum = np.real(np.fft.ifft2(spec))
    lum = 0.45 + 0.35 * lum / np.abs(lum).max()
    slow = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * np.exp(-(fr * 40) ** 2)))
    col = _hue((slow / np.abs(slow).max() * 0.3 + 0.3) % 1) * 0.6 + 0.4
    return _cam(np.clip(lum, 0.02, 1)[..., None] * col)


def neutral_detail(seed: int) -> np.ndarray:
    y, x = _grid()
    cy = cx = N / 2
    k = np.pi * 0.5 / (N / 2 * 0.95)
    lum = 0.5 + 0.4 * np.cos(k * ((y - cy) ** 2 + (x - cx) ** 2) + seed)
    t = _text_layer(seed, N * SS)
    lum = np.where(x < N / 2, lum, 0.15 + 0.7 * t)
    return _down(_cam(np.repeat(lum[..., None], 3, 2)))


SCENES: dict[str, Callable[[int], np.ndarray]] = {
    "zoneplate_colour": zoneplate_colour,
    "text_on_colour": text_on_colour,
    "colour_edges": colour_edges,
    "red_light": red_light,
    "texture": texture,
    "neutral_detail": neutral_detail,
}


def truth_of(rgb: np.ndarray, neutral: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = neutral / neutral.max()
    mw = weights @ n / weights.sum()
    return (rgb @ weights) / (weights.sum() * mw)


def mosaic(rgb, pattern, neutral, weights, iso_gain, seed) -> tuple[Cfa, np.ndarray]:
    """Mosaic an rgb scene (camera units). iso_gain = photo-electrons per unit
    at white, or None for no noise. Returns (cfa, truth)."""
    pattern = np.asarray(pattern)
    weights = np.asarray(weights, float)
    c = colour_map(pattern, rgb.shape[:2])
    v = np.take_along_axis(rgb, c[..., None], 2)[..., 0].astype(np.float64)
    if iso_gain is not None:
        rng = np.random.default_rng(seed)
        g = float(iso_gain)
        v = (rng.poisson(np.maximum(v, 0) * g) + rng.normal(0, 3, v.shape)) / g
    clipped = v >= 1.0
    v = np.minimum(v, 1.0)
    cfa = Cfa(v, pattern, np.asarray(neutral, float), clipped, weights)
    return cfa, truth_of(rgb, np.asarray(neutral, float), weights)
