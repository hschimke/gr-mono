"""Idea 11: a global palette of materials, labels per photosite."""
import numpy as np

from gate_helpers import two_material_step
from moire.baselines import merge4_up
from moire.ideas import palette
from moire.scenes import NEUTRAL, mosaic

RGGB = np.array([[0, 1], [1, 2]])


def test_palette_no_effect_returns_base_on_one_colour():
    cfa, _ = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, np.ones(3), None, 0)
    np.testing.assert_allclose(palette.palette_method(cfa), merge4_up(cfa), atol=1e-6)


def test_refine_places_boundary_between_photosites():
    cfa, truth_labels = two_material_step(col=33)   # hue step at an odd column
    pal = palette.fit_palette(cfa, 2)
    lab = palette.refine_labels(cfa, pal, palette.coarse_labels(cfa, pal), potts=1.0)
    assert (lab[:, 31] != lab[:, 34]).all()
    assert (lab[:, :32] == lab[0, 0]).mean() > 0.95


def test_step_output_matches_truth_on_both_sides():
    from moire.rust import rust_modes
    cfa, _, truth = two_material_step(col=33, with_truth=True)
    out = palette.palette_method(cfa, k=2)
    base = rust_modes([cfa])[0]["rust_pixel_local"]
    err = lambda o: np.abs(o[4:-4, 28:39] - truth[4:-4, 28:39]).mean()   # around the step
    assert err(out) < 0.5 * err(base)


def test_palette_mirror_invariant():
    from moire.invariants import phase_invariance
    phase_invariance(palette.palette_method)


def test_candidates_rank_by_count_then_label():
    co = np.array([[5, 5, 2], [5, 7, 2], [9, 9, 9]])
    c = palette._candidates(co)[:, 1, 1]
    assert list(c) == [7, 5, 9]       # own; then 5 and 9 (3 each) by smaller id; 2 (twice) left out


def test_palette_has_no_edge_blends():
    # Two materials with a hard edge: the palette must not invent the
    # blend colours that only edge blocks show.
    cfa, _ = two_material_step(col=33)
    pal = palette.fit_palette(cfa, 8)
    a = np.log([0.6 / 0.3, 0.1 / 0.3]); b = np.log([0.1 / 0.3, 0.6 / 0.3])
    d = np.minimum(np.hypot(*(pal - a).T), np.hypot(*(pal - b).T))
    assert d.max() < 0.15    # blends sit 0.6+ from both; texture alone spreads chroma ~0.1


def test_noisy_gain_stays_bounded():
    # Per-label pixel-local divides by a blurred plane that noise can bring
    # near zero; the correction must stay within 2x of the material's gain.
    from moire import cases
    c = cases.case("colour_edges", 0, 400, 128)
    pal = palette.fit_palette(c.cfa, 64)
    pg = palette._pal_gain(c.cfa, palette._rel(c.cfa, pal))
    lab = palette.coarse_labels(c.cfa, pal)
    for l, g in palette._label_gains(c.cfa, pal, lab, np.unique(lab), 2.0).items():
        for p in range(4):
            assert (g[p] <= 2 * pg[l, p] + 1e-9).all() and (g[p] >= pg[l, p] / 2 - 1e-9).all()
