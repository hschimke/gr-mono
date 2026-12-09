import numpy as np
from moire.carrier import estimate_ratio_carriers
from moire.compose import wb_gains
from moire.diffusion import diffuse_carriers, diffusion_method
from moire.scenes import mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.ones(3)


def test_B_flat_colour_exact():
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(diffusion_method(cfa), truth, atol=1e-9)
    np.testing.assert_allclose(diffusion_method(cfa, seed="D"), truth, atol=1e-6)


def test_B_preserves_colour_step():
    rgb = np.ones((64, 128, 3)) * np.array([0.6, 0.3, 0.1])
    rgb[:, 64:] = [0.1, 0.3, 0.6]
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    u = rgb * wb_gains(cfa)
    T2 = (u[..., 0] - u[..., 2]) / 2
    _, A2, _ = estimate_ratio_carriers(cfa)
    _, B2, _ = diffuse_carriers(cfa)
    for x in (61, 67):
        assert np.abs(B2 - T2)[8:-8, x].max() < np.abs(A2 - T2)[8:-8, x].max()
