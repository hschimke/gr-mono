"""Idea 8: give the output a Monochrome sensor's noise."""
import hashlib

import numpy as np

from moire import baselines, cases
from moire.ideas import mononoise
from moire.metrics import noise_curve_error
from moire.scenes import NEUTRAL, SCENES, mosaic

RGGB = np.array([[0, 1], [1, 2]])
PL_DIGEST = "8d0462e9187425af73cd13a50dbae40f4bdea559"  # pixel_local before the refactor


def test_pixel_local_refactor_identical():
    cfa, _ = mosaic(SCENES["texture"](1)[:96, :96], RGGB, NEUTRAL, np.ones(3), 400, 7)
    assert hashlib.sha1(baselines.pixel_local(cfa).tobytes()).hexdigest() == PL_DIGEST
    assert baselines.pixel_local_gains(cfa).shape == cfa.v.shape


def test_mono_noise_deterministic():
    c = cases.case("grey_ramps", 0, 400, 128)
    a, b = mononoise.mononoise_method(c.cfa), mononoise.mononoise_method(c.cfa)
    assert np.array_equal(a, b)
    c2 = cases.case("grey_ramps", 1, 400, 128)
    assert not np.array_equal(a, mononoise.mononoise_method(c2.cfa))


def test_noise_matches_mono_on_ramps():
    c = cases.case("grey_ramps", 0, 400, 256)
    out = mononoise.mononoise_method(c.cfa)
    # Band interiors: near the bands' strong edges the shrink backs off and
    # keeps the colour sensor's noise (a known limit, in the report).
    rows = np.r_[16:70, 101:155, 186:240]
    o, t, m = out[rows][:, 16:-16], c.truth[rows][:, 16:-16], c.mono_noisy[rows][:, 16:-16]
    assert noise_curve_error(o, t, m) < 0.15


def test_clean_input_is_left_alone():
    c = cases.case("grey_ramps", 0, None, 128)
    base = cases.baseline("rust_pixel_local", "grey_ramps", 0, None, 128)
    np.testing.assert_allclose(mononoise.mononoise_method(c.cfa), base, atol=1e-4)


def test_noiseless_detail_is_not_shrunk():
    c = cases.case("zoneplate_colour", 0, None, 128)
    base = cases.baseline("rust_pixel_local", "zoneplate_colour", 0, None, 128)
    np.testing.assert_allclose(mononoise.mononoise_method(c.cfa), base, atol=1e-4)


def test_mosaic_carries_noise_model():
    cfa, _ = mosaic(np.ones((8, 8, 3)) * 0.3, RGGB, NEUTRAL, np.ones(3), 400, 0)
    np.testing.assert_allclose(cfa.noise, ((3 / 400) ** 2, 1 / 400))
    cfa, _ = mosaic(np.ones((8, 8, 3)) * 0.3, RGGB, NEUTRAL, np.ones(3), None, 0)
    assert cfa.noise == (0.0, 0.0)
