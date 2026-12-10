"""Metrics for leftover grid, tone and noise against a Monochrome capture."""
import numpy as np

from moire.metrics import (carrier_energy, carrier_share, flat_noise, noise_curve_error,
                           nps_log_ratio, psnr_masked, tone_error)


def test_checkerboard_error_is_all_carrier():
    t = np.full((128, 128), 0.5)
    y, x = np.mgrid[:128, :128]
    assert carrier_share(t + 0.01 * (-1.0) ** (x + y), t) > 0.95


def test_white_noise_carrier_share_small():
    t = np.full((256, 256), 0.5)
    o = t + np.random.default_rng(0).normal(0, 0.01, t.shape)
    assert carrier_share(o, t) < 0.05


def test_carrier_energy_sees_grid_not_noise():
    rng = np.random.default_rng(2)
    y, x = np.mgrid[:256, :256]
    noise = 0.5 + rng.normal(0, 0.01, (256, 256))
    assert carrier_energy(noise + 0.01 * (-1.0) ** x) > 5 * carrier_energy(noise)


def test_tone_error_ignores_detail():
    t = np.full((64, 64), 0.5)
    y, x = np.mgrid[:64, :64]
    assert tone_error(t + 0.1 * (-1.0) ** x, t) < 1e-9
    assert abs(tone_error(t * 1.02, t) - 0.02) < 1e-9


def test_psnr_masked_uses_only_mask():
    t = np.full((64, 64), 0.5)
    o = t.copy(); o[:32] += 0.1
    m = np.zeros_like(t, bool); m[40:50, 20:40] = True
    assert psnr_masked(o, t, m) == np.inf


def test_noise_curve_error_zero_for_same_model():
    rng = np.random.default_rng(1)
    clean = np.tile(np.linspace(0.05, 0.9, 256), (256, 1))
    a = clean + rng.normal(0, 1, clean.shape) * np.sqrt(1e-5 + 1e-3 * clean)
    b = clean + rng.normal(0, 1, clean.shape) * np.sqrt(1e-5 + 1e-3 * clean)
    assert noise_curve_error(a, clean, b) < 0.05
    assert noise_curve_error(clean + 2 * (a - clean), clean, b) > 0.6


def test_nps_log_ratio_white_vs_smoothed():
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    a, b = rng.normal(0, 1, (128, 128)), rng.normal(0, 1, (128, 128))
    assert nps_log_ratio(a, b) < 0.2
    assert nps_log_ratio(gaussian_filter(a, 1.5), b) > 1.0


def test_flat_noise_tracks_sigma():
    rng = np.random.default_rng(4)
    base = np.full((192, 192), 0.3)
    s1, s2 = flat_noise(base + rng.normal(0, 0.01, base.shape)), flat_noise(base + rng.normal(0, 0.02, base.shape))
    assert 0.008 < s1 < 0.012 and 1.8 < s2 / s1 < 2.2
