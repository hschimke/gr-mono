import numpy as np
from scipy.ndimage import gaussian_filter
from moire.metrics import psnr, band_retention, grid, false_detail


def _img(seed=0):
    rng = np.random.default_rng(seed)
    return 0.5 + 0.2 * rng.standard_normal((256, 256))


def test_psnr_identical_is_inf():
    t = _img()
    assert psnr(t, t) == np.inf


def test_band_retention_perfect_is_one():
    t = _img()
    assert all(v == 1.0 for v in band_retention(t, t).values())


def test_band_retention_blur_kills_nyq():
    t = _img()
    b = band_retention(gaussian_filter(t, 2), t)
    assert b["nyq"] < 0.2
    t2 = gaussian_filter(_img(1), 6) * 10 + 0.5  # mostly low-frequency truth
    assert band_retention(gaussian_filter(t2, 0.5), t2)["low"] > 0.95


def test_grid_zero_on_flat_and_large_on_checkerboard():
    flat = np.full((256, 256), 0.4)
    assert grid(flat) < 1e-9
    yy, xx = np.mgrid[0:256, 0:256]
    cb = 0.4 * (1 + 0.1 * np.where((yy + xx) % 2 == 0, 1, -1))
    assert abs(grid(cb) - 10) < 0.5


def test_false_detail_zero_for_truth_positive_for_added_noise():
    t = gaussian_filter(_img(), 2)
    assert false_detail(t, t) == 0
    assert false_detail(t + 0.05 * np.random.default_rng(3).standard_normal(t.shape), t) > 0.1


def test_grid_err_zero_for_truth_with_aligned_detail():
    from moire.metrics import grid_err
    yy, xx = np.mgrid[0:256, 0:256]
    t = 0.4 + 0.1 * ((xx // 1) % 2)  # detail aligned to the grid
    assert grid(t) > 1
    assert grid_err(t, t) < 1e-9
    assert abs(grid_err(t * (1 + 0.05 * np.where((yy + xx) % 2 == 0, 1, -1)), t) - 5) < 1
