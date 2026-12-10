"""Spectral scenes: Monochrome truth in merge-4 units, and a Monochrome capture."""
import numpy as np

from moire import cases
from moire.baselines import merge4_up
from moire.metrics import noise_curve_error
from moire.spectral import render, sensor


def test_lift_round_trip():
    rgb = np.random.default_rng(0).uniform(0.05, 0.95, (500, 3))
    back = sensor.response(render.lift(rgb) @ sensor.basis(), sensor.LIGHTS["d65"])[:, :3]
    back /= sensor.neutral(sensor.LIGHTS["d65"])
    assert np.median(np.abs(back - rgb) / rgb) < 0.01


def test_flat_grey_truth_is_merge4():
    c = render.spectral_case(np.full((64, 64, 8), 0.4), sensor.LIGHTS["d65"], iso=None, seed=0)
    np.testing.assert_allclose(merge4_up(c.cfa), c.truth, rtol=1e-3)
    np.testing.assert_allclose(c.truth, 0.4, rtol=1e-9)


def test_grey_ramps_mono_capture_is_cleaner():
    c = cases.case("grey_ramps", 0, 400, 128)
    assert c.mono_noisy is not None
    # The Monochrome collects ~2.7x the photons: its noise is well below merge
    # 4's colour-sensor noise at the same pixel count is not the comparison;
    # against pixel mode (one site, one sample) it must be clearly lower.
    from moire.baselines import pixel
    assert noise_curve_error(pixel(c.cfa), c.truth, c.mono_noisy) > 0.3


def test_patch_chart_masks():
    c = cases.case("patch_chart", 0, None, 128)
    assert c.masks["neutral"].any() and c.masks["saturated"].any()
    assert not (c.masks["neutral"] & c.masks["saturated"]).any()


def test_spectral_truth_differs_from_rgb_weighting_on_saturated():
    c = cases.case("patch_chart", 0, None, 128)
    m = merge4_up(c.cfa)
    sat, neu = c.masks["saturated"], c.masks["neutral"]
    assert np.abs(m[neu] / c.truth[neu] - 1).max() < 1e-3
    assert np.abs(m[sat] / c.truth[sat] - 1).max() > 0.05
