import numpy as np
from moire.scenes import mosaic, NEUTRAL, SCENES
from moire.variational import solve, variational_method

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.ones(3)


def test_C_energy_decreases_monotonically():
    cfa, _ = mosaic(SCENES["colour_edges"](0)[:96, :96], RGGB, NEUTRAL, W1, 400, 0)
    *_, energies = solve(cfa, iters=60)
    e = np.array(energies)[::10]
    assert (np.diff(e) <= 1e-12 * abs(e[0])).all()
    assert e[-1] < e[0]


def test_C_flat_colour_exact():
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(variational_method(cfa, iters=50), truth, atol=1e-6)


def test_C_no_false_detail_on_smooth_ramp():
    yy, xx = np.mgrid[0:96, 0:96]
    rgb = (0.1 + 0.7 * (xx + yy) / 192)[..., None] * np.array([0.6, 0.3, 0.1]) / 0.6
    cfa, truth = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    # A linear ramp has ~no fine detail, so the false_detail ratio divides by
    # ~0; check the absolute false high-pass energy instead.
    from scipy.ndimage import gaussian_filter
    hp = lambda a: (a - gaussian_filter(a, 1.0))[16:-16, 16:-16]
    out = variational_method(cfa, iters=100)
    extra = np.maximum(np.abs(hp(out)) - np.abs(hp(truth)), 0)
    assert np.sqrt(np.mean(extra**2)) < 1e-3 * truth.mean()
