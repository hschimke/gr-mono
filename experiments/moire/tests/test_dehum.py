import numpy as np
from moire.compose import wb_gains
from moire.dehum import dehum_carriers, dehum_method
from moire.scenes import mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.ones(3)


def _true_C(rgb, cfa):
    u = rgb * wb_gains(cfa)
    R, G, B = u[..., 0], u[..., 1], u[..., 2]
    return (R - 2 * G + B) / 4, (R - B) / 2


def test_constant_colour_converges():
    rgb = np.ones((32, 128, 3)) * np.array([0.6, 0.3, 0.1])
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    C1, C2, _ = dehum_carriers(cfa)
    T1, T2 = _true_C(rgb, cfa)
    assert np.abs(C1 - T1)[8:-8, 8:-8].max() < 1e-4
    assert np.abs(C2 - T2)[8:-8, 8:-8].max() < 1e-4


def test_relocks_within_three_photosites():
    rgb = np.ones((32, 512, 3)) * np.array([0.6, 0.3, 0.1])
    rgb[:, 256:] = [0.1, 0.3, 0.6]
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    C1, C2, _ = dehum_carriers(cfa)
    T1, T2 = _true_C(rgb, cfa)
    step = np.abs(T2[0, 0] - T2[0, -1])
    err = np.abs(C2 - T2)[8:-8].max(axis=0)
    assert err[259:-8].max() < 0.05 * step
    assert err[8:254].max() < 0.05 * step


def test_variance_high_on_nyquist_luminance():
    flat = np.ones((64, 64, 3)) * 0.4 * NEUTRAL
    stripes = flat.copy()
    stripes[:, 1::2] *= 0.3  # grey stripes at Nyquist along rows
    _, _, v_flat = dehum_carriers(mosaic(flat, RGGB, NEUTRAL, W1, None, 0)[0])
    _, _, v_str = dehum_carriers(mosaic(stripes, RGGB, NEUTRAL, W1, None, 0)[0])
    assert np.median(v_str[8:-8, 8:-8]) > 10 * np.median(v_flat[8:-8, 8:-8])


def test_flat_colour_exact():
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(dehum_method(cfa), truth, atol=1e-6)
