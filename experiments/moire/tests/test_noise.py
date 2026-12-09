import numpy as np
from moire.noise import estimate_noise
from moire.scenes import mosaic, NEUTRAL


def test_noise_model_recovers_gain():
    yy, xx = np.mgrid[0:256, 0:256]
    rgb = (0.05 + 0.8 * xx / 256)[..., None] * NEUTRAL * np.ones(3)
    cfa, _ = mosaic(rgb, np.array([[0, 1], [1, 2]]), NEUTRAL, np.ones(3), 400, 0)
    a, b = estimate_noise(cfa)
    assert abs(b - 1 / 400) / (1 / 400) < 0.2
    assert a < 1e-3
