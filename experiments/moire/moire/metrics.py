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


# --- New paradigms (Dec 10): grid share, tone, noise against a Monochrome ---

CARRIER_R = 0.03  # Chebyshev radius around each Bayer carrier, cycles/photosite


def _freqs(shape):
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return fy, fx


def _carrier_band(shape) -> np.ndarray:
    fy, fx = _freqs(shape)
    ay, ax = np.abs(fy), np.abs(fx)
    band = np.zeros(shape, bool)
    for cy, cx in ((0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        band |= np.maximum(np.abs(ay - cy), np.abs(ax - cx)) <= CARRIER_R
    return band


def carrier_share(out, truth) -> float:
    """Share of the error's energy within the Bayer carrier bands: high means
    the error is a periodic grid, low means it is spread like noise."""
    e = _crop(out) - _crop(truth)
    P = np.abs(np.fft.fft2(e - e.mean())) ** 2
    tot = P.sum()
    return float(P[_carrier_band(e.shape)].sum() / tot) if tot > 0 else 0.0


def carrier_energy(out) -> float:
    """For real crops with no truth: the output's carrier-band energy over its
    energy above 0.25 cycles/photosite."""
    a = _crop(out)
    P = np.abs(np.fft.fft2(a - a.mean())) ** 2
    fy, fx = _freqs(a.shape)
    hi = np.maximum(np.abs(fy), np.abs(fx)) >= 0.25
    d = P[hi].sum()
    return float(P[_carrier_band(a.shape)].sum() / d) if d > 0 else 0.0


def psnr_masked(out, truth, mask) -> float:
    m = _crop(np.asarray(mask, bool))
    if not m.any():
        return float("nan")
    mse = np.mean((_crop(out)[m] - _crop(truth)[m]) ** 2)
    return np.inf if mse == 0 else float(10 * np.log10(1.0 / mse))


def _block_means(a):
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def tone_error(out, truth, mask=None) -> float:
    """RMS relative error of 2x2 block means: tone, not detail."""
    o, t = _block_means(_crop(out)), _block_means(_crop(truth))
    ok = t > 0.02
    if mask is not None:
        ok &= _block_means(_crop(np.asarray(mask, float))) > 0.5
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean(((o[ok] - t[ok]) / t[ok]) ** 2)))


def noise_curve(noisy, clean, bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Std of noisy - clean against the clean level, in equal-count bins."""
    c, e = _crop(clean).ravel(), (_crop(noisy) - _crop(clean)).ravel()
    edges = np.quantile(c, np.linspace(0, 1, bins + 1))
    centres, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c >= lo) & (c <= hi)
        if m.sum() < 50 or hi <= lo:
            centres.append((lo + hi) / 2); sig.append(np.nan)
            continue
        centres.append(float(np.median(c[m]))); sig.append(float(e[m].std()))
    return np.array(centres), np.array(sig)


def noise_curve_error(out, clean, ref_noisy) -> float:
    """Mean |log(sigma_out / sigma_ref)| over bins both curves fill, with the
    bins set by the clean image's levels."""
    _, so = noise_curve(out, clean)
    _, sr = noise_curve(ref_noisy, clean)
    ok = np.isfinite(so) & np.isfinite(sr) & (so > 0) & (sr > 0)
    return float(np.mean(np.abs(np.log(so[ok] / sr[ok])))) if ok.any() else float("nan")


def _radial_ps(a, bins: int = 16):
    P = np.abs(np.fft.fft2(a - a.mean())) ** 2
    fy, fx = _freqs(a.shape)
    r = np.hypot(fy, fx)
    idx = np.minimum((r / 0.5 * bins).astype(int), bins - 1)
    return np.bincount(idx.ravel(), P.ravel(), bins) / np.maximum(np.bincount(idx.ravel(), None, bins), 1)


def nps_log_ratio(noise_a, noise_b) -> float:
    """Mean |log| ratio of radially averaged power spectra (shape, and level)."""
    pa, pb = _radial_ps(noise_a), _radial_ps(noise_b)
    ok = (pa > 0) & (pb > 0)
    return float(np.mean(np.abs(np.log(pa[ok] / pb[ok]))))


def flat_noise(out) -> float:
    """Noise sigma of a real crop: robust Laplacian spread in its flattest
    quarter of 8x8 tiles."""
    from scipy.ndimage import convolve
    a = _crop(out)
    lap = convolve(a, np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float), mode="reflect")
    gy, gx = np.gradient(gaussian_filter(a, 2.0))
    g = gy ** 2 + gx ** 2
    t = 8
    h, w = (a.shape[0] // t) * t, (a.shape[1] // t) * t
    tg = g[:h, :w].reshape(h // t, t, w // t, t).mean(axis=(1, 3))
    tl = lap[:h, :w].reshape(h // t, t, w // t, t).transpose(0, 2, 1, 3).reshape(h // t, w // t, t * t)
    flat = tg <= np.quantile(tg, 0.25)
    vals = tl[flat].ravel()
    return float(1.4826 * np.median(np.abs(vals - np.median(vals))) / np.sqrt(20))
