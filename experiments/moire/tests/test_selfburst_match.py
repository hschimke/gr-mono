import numpy as np
from scipy.ndimage import gaussian_filter, shift
from moire.selfburst.match import find_matches


def _periodic(p=7.0, n=128):
    y, x = np.mgrid[:n, :n]
    return 0.5 + 0.3 * np.sin(2 * np.pi * x / p) * np.cos(2 * np.pi * y / 13.0)


def test_finds_odd_period_with_subpixel_accuracy():
    g = _periodic(7.0)
    m = find_matches(g, np.full(g.shape, 1e-6))
    i = len(m.ref_y) // 2
    assert np.any((np.abs(np.abs(m.dx[i]) - 7.0) < 0.1) & (np.abs(m.dy[i]) < 0.1))


def test_fractional_shift_recovered():
    rng = np.random.default_rng(0)
    tex = gaussian_filter(rng.random((96, 96)), 1.5)
    g = np.concatenate([tex, shift(tex, (0, 2.5), order=3, mode="wrap")], axis=1)
    m = find_matches(g, np.full(g.shape, 1e-6), search=100)
    i = np.where((m.ref_y == 40) & (m.ref_x == 40))[0][0]
    b = np.argmin(m.cost[i])
    assert abs(m.dx[i, b] - (96 + 2.5)) < 0.15 and abs(m.dy[i, b]) < 0.15


def test_no_repetition_costs_high():
    g = np.random.default_rng(1).random((96, 96))
    m = find_matches(g, np.full(g.shape, 1e-4))
    assert np.median(m.cost.min(axis=1)) > 10


def test_dark_patches_and_borders_are_finite():
    g = np.zeros((64, 64)); g[:, 32:] = _periodic(7.0, 64)[:, 32:]
    m = find_matches(g, np.full(g.shape, 1e-6))
    assert np.all(np.isfinite(m.gain)) and np.all((m.gain >= 0.25) & (m.gain <= 4))
    assert np.all(m.ref_y + 8 <= 64) and np.all(m.ref_x + 8 <= 64)
