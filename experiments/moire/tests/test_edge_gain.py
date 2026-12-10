"""E: B rewritten as a per-photosite gain, so neighbours never set a value."""
import numpy as np
import pytest
from moire import diffusion
from moire.edge_gain import edge_gain_method, edge_gains
from moire.scenes import mosaic, NEUTRAL, SCENES

RGGB = np.array([[0, 1], [1, 2]]); W1 = np.ones(3)


@pytest.fixture(autouse=True)
def frozen_b(monkeypatch):
    monkeypatch.setattr(diffusion, "ITERS", 5)
    monkeypatch.setattr(diffusion, "KAPPA_MULT", 0.25)
    monkeypatch.setattr(diffusion, "OUTER", 1)


def test_flat_colour_exact():
    cfa, t = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(edge_gain_method(cfa), t, atol=1e-5)  # the gain floor shaves ~1e-6 off weak channels, as in pixel-local


def test_output_is_own_sample_times_gain():
    # A photosite that reads zero stays zero, whatever its neighbours say.
    cfa, _ = mosaic(SCENES["texture"](0)[:96, :96], RGGB, NEUTRAL, W1, None, 0)
    cfa.v[40, 41] = 0.0
    assert edge_gain_method(cfa)[40, 41] == 0.0
    out, g = edge_gain_method(cfa), edge_gains(cfa)
    np.testing.assert_allclose(out, cfa.v * g, atol=1e-12)


def test_weak_channel_fades_to_neutral_gain():
    # Deep red: blue sites see almost nothing. Their gain must stay finite and
    # near the neutral one, not divide noise by noise.
    cfa, _ = mosaic(np.ones((64, 64, 3)) * np.array([0.8, 0.02, 0.0005]), RGGB, NEUTRAL, W1, 400, 0)
    g = edge_gains(cfa)
    assert np.isfinite(g).all() and np.abs(g).max() < 50
