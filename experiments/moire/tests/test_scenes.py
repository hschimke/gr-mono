import numpy as np
import pytest
from moire.cfa import colour_map
from moire.scenes import SCENES, mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.array([1.0, 1, 1])


def test_neutral_flat_truth_is_flat():
    rgb = np.ones((8, 8, 3)) * 0.3 * NEUTRAL
    cfa, truth = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(truth, 0.3, atol=1e-12)


def test_mosaic_samples_right_channel():
    rgb = np.random.default_rng(0).random((6, 8, 3)) * 0.5
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    c = colour_map(RGGB, (6, 8))
    np.testing.assert_array_equal(cfa.v, np.take_along_axis(rgb, c[..., None], 2)[..., 0])


@pytest.mark.parametrize("name", SCENES)
def test_scenes_shapes_and_range(name):
    rgb = SCENES[name](0)
    assert rgb.shape == (512, 512, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1.2


def test_noise_seeded():
    rgb = SCENES["texture"](0)
    a, _ = mosaic(rgb, RGGB, NEUTRAL, W1, 400, 7)
    b, _ = mosaic(rgb, RGGB, NEUTRAL, W1, 400, 7)
    c, _ = mosaic(rgb, RGGB, NEUTRAL, W1, 400, 8)
    np.testing.assert_array_equal(a.v, b.v)
    assert np.abs(a.v - c.v).max() > 0
