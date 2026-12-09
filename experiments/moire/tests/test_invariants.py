"""The five Review Focus invariants, for every registered method."""
import numpy as np
import pytest
from moire.baselines import merge4_up
from moire.metrics import grid
from moire.registry import METHODS
from moire.scenes import mosaic, NEUTRAL, SCENES

RGGB = np.array([[0, 1], [1, 2]])
GRBG = np.array([[1, 0], [2, 1]])
W1 = np.ones(3)
RED = np.array([1.0, 0.1, 0.02])
GRIDDY = {"pixel"}  # pixel mode keeps the filter grid by design
# Recursive filters put their diffuse prior at one end of each line, so a
# mirror differs at the ~1e-5 level near the frame edge (numerics only).
MIRROR_TOL = {"D_dehum": 2e-5}


def _tex(n=96):
    return SCENES["texture"](3)[:n, :n]


@pytest.mark.parametrize("name", METHODS)
def test_clip_rule_all_methods(name):
    if name in GRIDDY:
        pytest.xfail("pixel mode clamps at white instead of using the block rule, as in Rust")
    rgb = _tex()
    rgb[:48] = 1.1 * NEUTRAL  # green sites clip, red and blue don't
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    out = METHODS[name](cfa)
    np.testing.assert_array_equal(out[:48], merge4_up(cfa)[:48])


@pytest.mark.parametrize("name", METHODS)
def test_dark_noise_finite_all_methods(name):
    rng = np.random.default_rng(5)
    cfa, _ = mosaic(np.zeros((64, 64, 3)), RGGB, NEUTRAL, W1, None, 0)
    cfa.v = rng.normal(0, 0.002, cfa.v.shape)
    out = METHODS[name](cfa)
    assert np.isfinite(out).all()
    assert np.abs(out).mean() < 0.01


@pytest.mark.parametrize("name", METHODS)
def test_phase_invariance_all_methods(name):
    # Mirroring an even-width RGGB mosaic gives GRBG with the same 2x2 blocks.
    rgb = _tex()
    a, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    b, _ = mosaic(rgb[:, ::-1].copy(), GRBG, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(METHODS[name](b), METHODS[name](a)[:, ::-1], atol=MIRROR_TOL.get(name, 1e-6))


@pytest.mark.parametrize("name", METHODS)
def test_red_weights_flat_neutral_all_methods(name):
    if name in GRIDDY:
        pytest.xfail("pixel mode turns greys into dots under a filter, by design")
    cfa, _ = mosaic(np.ones((96, 96, 3)) * 0.4 * NEUTRAL, RGGB, NEUTRAL, RED, None, 0)
    assert grid(METHODS[name](cfa)) < 0.01


@pytest.mark.parametrize("name", METHODS)
def test_flat_colour_borders_all_methods(name):
    if name in GRIDDY:
        pytest.xfail("pixel mode shows the filter grid on colour, by design")
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    assert np.abs(METHODS[name](cfa) - truth).max() < 1e-3
