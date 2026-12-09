import numpy as np
from moire.baselines import pixel_local
from moire.hybrid import edge_weight, hybrid_method
from moire.scenes import SCENES, mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
W1 = np.ones(3)


def test_flat_colour_exact():
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(hybrid_method(cfa), truth, atol=1e-5)


def test_constant_hue_detail_uses_the_wide_window():
    # Zone plate: brightness detail up to Nyquist, hue constant down each column.
    cfa, _ = mosaic(SCENES["zoneplate_colour"](0)[:, 200:328], RGGB, NEUTRAL, W1, None, 0)
    w = edge_weight(cfa)
    assert w[16:-16, 16:-16].mean() < 0.1
    assert np.abs(hybrid_method(cfa) - pixel_local(cfa))[16:-16, 16:-16].mean() < 2e-3


def test_hue_edge_uses_the_narrow_window():
    rgb = np.ones((64, 128, 3)) * np.array([0.6, 0.3, 0.1])
    rgb[:, 64:] = [0.1, 0.3, 0.6]
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    w = edge_weight(cfa)
    assert w[16:-16, 62:66].min() > 0.9
    assert w[16:-16, :40].max() < 0.1 and w[16:-16, 90:].max() < 0.1


def test_disagreement_trigger_fires_on_fine_coloured_text(monkeypatch):
    from moire import diffusion, hybrid
    # B as tuned (a narrow window); its untuned 50 steps are nearly as wide
    # as the wide field, so there would be nothing to disagree about.
    monkeypatch.setattr(diffusion, "ITERS", 5)
    monkeypatch.setattr(diffusion, "KAPPA_MULT", 0.25)
    cfa, _ = mosaic(SCENES["text_on_colour"](0)[:128, :128], RGGB, NEUTRAL, W1, None, 0)
    off = edge_weight(cfa)[16:-16, 16:-16].mean()
    monkeypatch.setattr(hybrid, "DISAGREE_TAU", 0.1)
    on = edge_weight(cfa)[16:-16, 16:-16].mean()
    assert on > 0.5 and on > off + 0.2
