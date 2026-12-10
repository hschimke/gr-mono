import numpy as np
import pytest
from moire import diffusion
from moire.diffusion import diffusion_method
from moire.metrics import psnr, false_detail
from moire.scenes import SCENES, mosaic, NEUTRAL
from moire.selfburst.method import selfburst_maps, selfburst_method



@pytest.fixture(autouse=True)
def tuned_b(monkeypatch):
    # B as frozen (results/tuning.csv), without touching other modules' settings.
    monkeypatch.setattr(diffusion, "ITERS", 5)
    monkeypatch.setattr(diffusion, "KAPPA_MULT", 0.25)
    monkeypatch.setattr(diffusion, "OUTER", 1)


RGGB = np.array([[0, 1], [1, 2]]); W1 = np.ones(3)


def test_flat_colour_exact():
    cfa, t = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(selfburst_method(cfa), t, atol=1e-5)


def test_non_repeating_is_b():
    cfa, _ = mosaic(SCENES["texture"](0)[:128, :128], RGGB, NEUTRAL, W1, 4000, 0)
    m = selfburst_maps(cfa)
    assert m["coverage"][16:-16, 16:-16].mean() < 0.2
    assert np.abs(m["mono"] - diffusion_method(cfa))[16:-16, 16:-16].mean() < 2e-3


def test_flat_noise_is_not_cloned():
    cfa, t = mosaic(np.full((128, 128, 3), 0.2) * NEUTRAL, RGGB, NEUTRAL, W1, 400, 0)
    fb = false_detail(diffusion_method(cfa), t)
    assert false_detail(selfburst_method(cfa), t) <= max(1.1 * fb, fb + 0.01)


def test_bricks_beat_b_clean_and_noisy():
    for iso in (None, 400):
        cfa, t = mosaic(SCENES["bricks"](0)[:192, :192], RGGB, NEUTRAL, W1, iso, 0)
        m = selfburst_maps(cfa)
        assert m["coverage"][16:-16, 16:-16].mean() > 0.5
        assert psnr(m["mono"], t) > psnr(diffusion_method(cfa), t)


def test_text_wrong_glyph_copies_do_not_lose_to_b():
    # Different letters pass the patch match (the blurred B guide hides how
    # they differ); pass 2 must reject their samples against the copies'
    # own consensus, so text is no worse than B.
    cfa, t = mosaic(SCENES["text_page"](0)[:256, :256], RGGB, NEUTRAL, W1, None, 0)
    assert psnr(selfburst_method(cfa), t) >= psnr(diffusion_method(cfa), t) + 0.2
