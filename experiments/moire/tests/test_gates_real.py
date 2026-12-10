"""The real-data gates' measurers, each on a planted effect."""
import numpy as np

from gate_helpers import lamp_planes, radial_scale, synthetic_block_planes, two_colour_planes
from moire.gates import ca, glow, noise, palette


def test_ca_recovers_planted_magnification():
    planes = synthetic_block_planes(seed=0)
    planes[0] = radial_scale(planes[0], 1.002)       # R magnified 0.2%
    fit = ca.measure(planes)
    assert abs(fit.k["R"] - 0.002) < 0.0005 and abs(fit.k["B"]) < 0.0005


def test_ca_shift_unbiased_near_threshold():
    # Phase correlation with a parabolic peak pulls small shifts toward 0;
    # the gate's threshold is 0.25 photosite, so it must read 0.25 and 0.5.
    planes = synthetic_block_planes(seed=0, shape=(1024, 1536))
    rmax = np.hypot(511.5, 767.5)
    for want in (0.25, 0.5):
        p = planes.copy()
        p[0] = radial_scale(p[0], 1 + want / (0.9 * rmax * 2))
        got = ca.measure(p).shift_outer["R"]
        assert abs(got - want) < 0.05, (want, got)


def test_glow_reach_of_uniform_glow():
    planes, clipped = lamp_planes(chroma=(0.6, 0.3, 0.1), glow_blocks=12)
    assert glow.reach_blocks(planes, clipped)[0] >= 10


def test_glow_reach_short_when_chroma_changes():
    planes, clipped = lamp_planes(chroma=(0.6, 0.3, 0.1), glow_blocks=12)
    h, w = clipped.shape
    y, x = np.mgrid[0:h, 0:w]
    far = np.hypot(y - h / 2, x - w / 2) > 9
    planes[0, far] *= 0.3                            # the glow turns blue beyond 3 rings
    assert glow.reach_blocks(planes, clipped)[0] <= 4


def test_palette_two_colours_fully_covered():
    assert palette.uncovered_share(two_colour_planes(), k=4) < 0.01


def test_noise_fit_recovers_model():
    rng = np.random.default_rng(0)
    clean = np.tile(np.linspace(0.02, 0.8, 512), (256, 1))
    planes = np.stack([clean + rng.normal(size=clean.shape) * np.sqrt(1e-6 + 4e-4 * clean) for _ in range(4)])
    a, b = noise.fit_noise(planes, np.zeros(clean.shape, bool))
    assert abs(b - 4e-4) / 4e-4 < 0.15
