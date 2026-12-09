import numpy as np
from moire.carrier import carrier_method, ratio_carrier_method
from moire.compose import compose
from moire.metrics import band_retention, grid_err
from moire.scenes import SCENES, mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.ones(3)


def test_compose_gains_with_true_carriers_is_exact():
    rgb = np.random.default_rng(0).random((16, 20, 3)) * 0.8
    cfa, truth = mosaic(rgb, RGGB, NEUTRAL, np.array([1, 0.1, 0.02]), None, 0)
    g = NEUTRAL.max() / NEUTRAL
    u = rgb * g
    R, G, B = u[..., 0], u[..., 1], u[..., 2]
    np.testing.assert_allclose(compose(cfa, (R - 2 * G + B) / 4, (R - B) / 2, gains=g), truth, atol=1e-12)


def test_flat_colour_exact():
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(carrier_method(cfa), truth, atol=1e-9)


def test_neutral_detail_passes_luminance():
    cfa, truth = mosaic(SCENES["neutral_detail"](0), RGGB, NEUTRAL, W1, None, 0)
    assert band_retention(carrier_method(cfa), truth)["high"] > 0.95


def test_grid_small_on_text_on_colour():
    cfa, t = mosaic(SCENES["text_on_colour"](0), RGGB, NEUTRAL, W1, None, 0)
    from moire.baselines import pixel_local
    ref = grid_err(pixel_local(cfa), t)
    assert grid_err(carrier_method(cfa), t) < ref
    assert grid_err(ratio_carrier_method(cfa), t) < ref


def test_ratio_exact_on_constant_hue_detail():
    cfa, t = mosaic(SCENES["zoneplate_colour"](0)[:, 200:300], RGGB, NEUTRAL, W1, None, 0)
    assert band_retention(ratio_carrier_method(cfa), t)["high"] > 0.95
