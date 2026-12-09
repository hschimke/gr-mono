"""Scores against a known truth (synthetic) and without one (real files).
All metrics skip a 16-photosite border."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

BORDER = 16
BANDS = {"low": (0.0, 0.125), "mid": (0.125, 0.25), "high": (0.25, 0.4), "nyq": (0.4, 0.5001)}


def _crop(a: np.ndarray) -> np.ndarray:
    return a[BORDER:-BORDER, BORDER:-BORDER]


def psnr(out, truth) -> float:
    mse = np.mean((_crop(out) - _crop(truth)) ** 2)
    return np.inf if mse == 0 else float(10 * np.log10(1.0 / mse))


def band_retention(out, truth) -> dict[str, float]:
    t = _crop(truth)
    e = _crop(out) - t
    T = np.fft.fft2(t - t.mean())
    E = np.fft.fft2(e)
    fy = np.fft.fftfreq(t.shape[0])[:, None]
    fx = np.fft.fftfreq(t.shape[1])[None, :]
    # Chebyshev radius so the (pi,0) and (pi,pi) corners both count as Nyquist.
    fr = np.maximum(np.abs(fy), np.abs(fx))
    res = {}
    for k, (lo, hi) in BANDS.items():
        m = (fr >= lo) & (fr < hi)
        te = np.sum(np.abs(T[m]) ** 2)
        ee = np.sum(np.abs(E[m]) ** 2)
        res[k] = 1.0 if ee == 0 else float(1 - ee / te) if te > 0 else float("-inf")
    return res


def grid(out, tile_blocks: int = 32) -> float:
    """Spatially consistent 2x2-position deviation, percent of brightness."""
    a = _crop(out)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    blocks = a[:h, :w].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3)  # by, bx, 2, 2
    dev = blocks - blocks.mean(axis=(2, 3), keepdims=True)
    ty, tx = blocks.shape[0] // tile_blocks, blocks.shape[1] // tile_blocks
    dev = dev[: ty * tile_blocks, : tx * tile_blocks]
    tiles = dev.reshape(ty, tile_blocks, tx, tile_blocks, 2, 2).mean(axis=(1, 3))
    mean = a.mean()
    return float(np.sqrt(np.mean(tiles**2)) / mean * 100) if mean > 0 else float("nan")


def _hp(a):
    return a - gaussian_filter(a, 1.0)


def false_detail(out, truth) -> float:
    """Fine-scale energy the output has beyond the truth's; lower is better."""
    ho, ht = np.abs(_crop(_hp(out))), np.abs(_crop(_hp(truth)))
    # Floor: a scene with almost no fine detail is scored against 0.1% of its
    # signal, so a nearly flat truth doesn't divide by ~0.
    denom = max(np.sum(ht**2), 1e-6 * np.sum(_crop(truth) ** 2))
    return float(np.sum(np.maximum(ho - ht, 0) ** 2) / denom) if denom > 0 else 0.0


def grid_err(out, truth) -> float:
    """Grid of the error image, percent of the truth's brightness. On
    synthetic scenes this separates artefact grid from real detail that
    happens to line up with the 2x2 blocks."""
    e = out - truth
    return grid(e + 1.0) * (_crop(e + 1.0).mean() / _crop(truth).mean())
