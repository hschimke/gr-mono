"""Idea 4a: tone from the Monochrome's own spectral response, as fitted
per-light weights."""
import numpy as np

from moire import cases
from moire.ideas import spectral_gain
from moire.spectral import sensor, weights


def test_fitted_weights_reproduce_grey():
    w = weights.mono_weights("bb6500")
    n = sensor.neutral(sensor.blackbody(6500))
    white = sensor.response(np.ones(sensor.WL.size), sensor.blackbody(6500))
    assert abs(w @ n * (white[:3].max()) - white[3]) / white[3] < 0.02


def test_fitted_weights_beat_equal_weights_on_random_spectra():
    rng = np.random.default_rng(9)
    refl = np.clip(rng.uniform(0, 1, (2000, 31)), 0, 1)
    r = sensor.response(refl, sensor.blackbody(6500))
    w = weights.mono_weights("bb6500")
    eq = np.ones(3) * (r[:, 3].sum() / r[:, :3].sum())
    err = lambda ww: np.median(np.abs(r[:, :3] @ ww - r[:, 3]) / r[:, 3])
    assert err(w) < err(eq)


def test_tone_flat_grey_is_base():
    from moire.rust import rust_modes
    from moire.spectral import render
    c = render.spectral_case(np.full((64, 64, 8), 0.4), sensor.LIGHTS["d65"], iso=None, seed=0)
    np.testing.assert_allclose(spectral_gain.tone_method(c.cfa), rust_modes([c.cfa])[0]["rust_pixel_local"], rtol=1e-6)


def test_cosited_removes_gradient_bias():
    from moire.ideas.spectral_gain import cosited
    x = np.arange(32, dtype=float)
    ramp = np.tile(x, (32, 1))
    vb = ramp.reshape(16, 2, 16, 2).transpose(1, 3, 0, 2).reshape(4, 16, 16)
    c = cosited(vb)
    np.testing.assert_allclose(c[0][:, 1:-1], c[3][:, 1:-1], atol=1e-9)


def test_factor_fades_in_noise():
    c = cases.case("patch_chart", 0, 400, 128)
    clean = cases.case("patch_chart", 0, None, 128)
    neu = c.masks["neutral"]
    f_noisy = spectral_gain.tone_factor(c.cfa, 0.75)
    f_clean = spectral_gain.tone_factor(clean.cfa, 0.75)
    # On neutral patches the clean factor is 1; noise must not push it far.
    assert np.abs(f_noisy[neu] - 1).mean() < 2 * np.abs(f_clean[neu] - 1).mean() + 0.005


def test_factor_has_no_block_steps():
    # A horizontal hue ramp: the factor must change smoothly, not hold
    # flat over each 2x2 block and jump between them.
    from moire.scenes import NEUTRAL, mosaic
    x = np.linspace(0, 1, 64)
    img = np.stack([0.2 + 0.5 * x, 0.4 + 0 * x, 0.6 - 0.4 * x], -1)[None].repeat(64, 0)
    cfa, _ = mosaic(img, np.array([[0, 1], [1, 2]]), NEUTRAL, np.ones(3), None, 0)
    d = np.diff(spectral_gain.tone_factor(cfa, 0.75)[32, 8:-8])
    assert np.abs(d[0::2]).min() > 0.2 * np.abs(d).mean()
    assert np.abs(d[1::2]).min() > 0.2 * np.abs(d).mean()
