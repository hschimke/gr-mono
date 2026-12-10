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


# --- Scenes with repetition (the self-burst experiment) ---------------------
# Periods are deliberately odd or fractional in photosites, so copies of a
# patch were sampled through different colour filters.


def _stamp(seed: int, ph: int, pw: int) -> np.ndarray:
    """Fine band-limited detail tiled with period (ph, pw) output photosites,
    at 4x: the shared 'stamp' every repeated element carries."""
    rng = np.random.default_rng(1000 + seed)
    tile = rng.normal(size=(ph * SS, pw * SS))
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(ph * SS), np.fft.fftfreq(pw * SS), indexing="ij"))
    tile = np.real(np.fft.ifft2(np.fft.fft2(tile) * (f < 0.45 / SS)))
    tile /= np.abs(tile).max()
    reps = (N * SS // tile.shape[0] + 2, N * SS // tile.shape[1] + 2)
    return np.tile(tile, reps)


def bricks(seed: int) -> np.ndarray:
    y, x = _grid()
    rng = np.random.default_rng(seed)
    bw, bh, mortar = 23.0, 11.0, 1.5             # brick period 23 x 11 photosites
    row = np.floor(y / bh)
    xs = x + (row % 2) * bw / 2 + seed * 3.0      # running bond, half-brick offset
    col = np.floor(xs / bw)
    in_mortar = (y % bh < mortar) | (xs % bw < mortar)
    base = np.array([0.62, 0.28, 0.18]) * (1 + 0.2 * (seed % 3))
    shade = 1 + 0.1 * (rng.random((int(row.max()) + 2, int(col.max()) + 2)) - 0.5) * 2
    sh = shade[row.astype(int), col.astype(int)]
    # Detail stamped identically into every brick (brick coordinates).
    st = _stamp(seed, int(bh), int(bw))
    by = ((y % bh) * SS).astype(int)
    bx = ((xs % bw) * SS).astype(int)
    det = st[by, bx]
    brick = (sh * (0.75 + 0.25 * det))[..., None] * base
    out = np.where(in_mortar[..., None], np.array([0.55, 0.53, 0.5]), brick)
    return _down(_cam(np.clip(out, 0.01, 1)))


def text_page(seed: int) -> np.ndarray:
    n = N * SS
    y, x = _grid()
    page = np.array([0.92, 0.88, 0.78])
    t = _text_layer(seed, n)[..., None]
    line = np.floor(y / 9.0)
    ink = np.where(((line + seed) % 3 == 0)[..., None], _hue(((line * 0.37) % 1)[..., None][..., 0]) * 0.6,
                   np.array([0.08, 0.08, 0.1]))
    return _down(_cam(page * (1 - t) + ink * t))


def weave(seed: int) -> np.ndarray:
    y, x = _grid()
    p = 1.55 + 0.05 * seed                          # thread pitch; weave period ~3.1 photosites
    ix, iy = np.floor(x / p), np.floor(y / p)
    fx, fy = (x / p) % 1, (y / p) % 1
    warp_on_top = (ix + iy) % 2 == 0
    a = _hue(np.array((0.05 + 0.3 * seed) % 1))
    b = _hue(np.array((0.55 + 0.3 * seed) % 1))
    prof_w = 0.55 + 0.45 * np.sin(np.pi * fx)       # warp runs vertically: shaded across x
    prof_f = 0.55 + 0.45 * np.sin(np.pi * fy)
    out = np.where(warp_on_top[..., None], prof_w[..., None] * a, prof_f[..., None] * b)
    return _down(_cam(out * 0.85))


def facade(seed: int) -> np.ndarray:
    y, x = _grid()
    rng = np.random.default_rng(seed)
    wall = np.array([0.7, 0.66, 0.6])
    out = np.ones(x.shape + (3,)) * wall
    # Window grid whose period drifts ~1% per window (perspective).
    def edges(p0):
        e, pos, p = [], 6.0 + seed, p0
        while pos < N:
            e.append((pos, p)); pos += p; p *= 1.01
        return e
    palette = [_hue(np.array(t)) * 0.8 for t in (0.0, 0.15, 0.55, 0.7)]
    for (wy, py) in edges(41.0):
        for (wx, px) in edges(33.0):
            w, h = px * 0.62, py * 0.7
            frame = (x >= wx) & (x < wx + w) & (y >= wy) & (y < wy + h)
            glass = (x >= wx + 1.5) & (x < wx + w - 1.5) & (y >= wy + 1.5) & (y < wy + h - 1.5)
            colr = palette[rng.integers(len(palette))]
            slat = 0.6 + 0.4 * np.cos(2 * np.pi * (y - wy) / 2.5)   # blinds near Nyquist
            out[frame] = 0.95
            out[glass] = (slat[glass][:, None] * colr)
    return _down(_cam(out))


def near_repeat(seed: int) -> np.ndarray:
    """Adversarial: glyphs that look alike but differ (O Q C G 0 D), and a
    texture whose cells repeat with random per-cell variation."""
    n = N * SS
    y, x = _grid()
    rng = np.random.default_rng(seed)
    img = Image.new("L", (n, n // 2), 0)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=11 * SS)
    for r in range(0, n // 2 - 14 * SS, 15 * SS):
        for c in range(0, n - 10 * SS, 9 * SS):
            d.text((c, r), "OQCG0D"[rng.integers(6)], fill=255, font=font)
    t = np.asarray(img, float) / 255
    top = np.array([0.85, 0.8, 0.7]) * (1 - t[..., None]) + np.array([0.1, 0.12, 0.4]) * t[..., None]
    st = _stamp(seed, 13, 17)[: n // 2, :n]
    cell = rng.normal(size=(n // 2 // (13 * SS) + 2, n // (17 * SS) + 2))
    yy, xx = y[n // 2:] , x[n // 2:]
    var = cell[((yy - N / 2) // 13).astype(int), (xx // 17).astype(int)]
    det = st + 0.5 * var * np.sin(2 * np.pi * xx / 5.3 + var)
    bot = (0.45 + 0.2 * det)[..., None] * np.array([0.3, 0.6, 0.35])
    return _down(_cam(np.clip(np.concatenate([top, bot], 0), 0.01, 1)))


def hue_repeat(seed: int) -> np.ndarray:
    """Adversarial: one luminance pattern, repeated in two hues (equal raw sum)."""
    y, x = _grid()
    st = _stamp(seed, 21, 19)[: N * SS, : N * SS // 2]
    lum = 0.45 + 0.3 * np.concatenate([st, st], 1)   # right half repeats the left exactly
    a = _hue(np.array((0.0 + 0.1 * seed) % 1))
    b = _hue(np.array((0.45 + 0.1 * seed) % 1))
    a, b = a / (a * NEUTRAL).sum(), b / (b * NEUTRAL).sum()   # equal camera-unit sum
    col = np.where((x < N / 2)[..., None], a, b)
    return _down(_cam(lum[..., None] * col))


def clipped_highlights(seed: int) -> np.ndarray:
    """Highlights that clip 1 or 2 channels while leaving companion channels
    unclipped: bright neutral sky gradient (top half, G clips while R/B stay
    linear) plus saturated red/amber lights (bottom half, R clips ahead of G/B)."""
    y, x = _grid()
    rng = np.random.default_rng(seed)
    cy = cx = N / 2
    # Top half: smooth neutral sky + subtle cloud texture, 0.7..1.45 * NEUTRAL
    ramp = 0.7 + 0.75 * np.clip((x - (cx - 60)) / 120.0, 0.0, 1.0)
    cloud = 0.08 * np.sin(2 * np.pi * x / 17.0 + seed) * np.cos(2 * np.pi * y / 13.0)
    sky = np.maximum(ramp + cloud, 0.1)[..., None] * np.ones(3)
    # Bottom half: dark background with warm/red lights placed near centre so 128^2 hits them
    night = np.full((N * SS, N * SS, 3), 0.04)
    for k in range(4):
        ly = cy + rng.uniform(12, 54)
        lx = cx + rng.uniform(-48, 48)
        d = np.hypot(y - ly, x - lx)
        glow = 1.6 * np.exp(-d / 8.0) + 1.4 * np.exp(-(d / 3.0) ** 2)
        col = np.array([1.0, rng.uniform(0.18, 0.45), rng.uniform(0.05, 0.2)])
        night += glow[..., None] * col
    img = np.where((y < cy)[..., None], sky, night)
    return _down(_cam(img))


SCENES: dict[str, Callable[[int], np.ndarray]] = {
    "zoneplate_colour": zoneplate_colour,
    "text_on_colour": text_on_colour,
    "colour_edges": colour_edges,
    "red_light": red_light,
    "texture": texture,
    "neutral_detail": neutral_detail,
    "bricks": bricks,
    "text_page": text_page,
    "weave": weave,
    "facade": facade,
    "near_repeat": near_repeat,
    "hue_repeat": hue_repeat,
}
OLD_SCENES = ("zoneplate_colour", "text_on_colour", "colour_edges", "red_light", "texture", "neutral_detail")
REPEAT_SCENES = ("bricks", "text_page", "weave", "facade")
ADVERSARIAL_SCENES = ("near_repeat", "hue_repeat")
TUNE_SCENES = OLD_SCENES + REPEAT_SCENES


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
    noise = (0.0, 0.0) if iso_gain is None else ((3.0 / float(iso_gain)) ** 2, 1.0 / float(iso_gain))
    cfa = Cfa(v, pattern, np.asarray(neutral, float), clipped, weights, noise)
    return cfa, truth_of(rgb, np.asarray(neutral, float), weights)
