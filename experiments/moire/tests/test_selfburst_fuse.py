import numpy as np
from moire.carrier import wb_domain
from moire.cfa import colour_map
from moire.scenes import SCENES, mosaic, NEUTRAL
from moire.selfburst.fuse import fuse, guide_rgb, match_guide
from moire.selfburst.match import find_matches

RGGB = np.array([[0, 1], [1, 2]]); W1 = np.ones(3)


def _periodic_rgb(px=7, py=9, n=128):
    y, x = np.mgrid[:n, :n]
    f = lambda t: np.sin(2 * np.pi * t) + 0.5 * np.cos(4 * np.pi * t)   # no half-period symmetry
    base = 0.4 + 0.15 * f(x / px) * f(y / py)
    return np.stack([base * 0.9, base * 0.5, base * 0.3 + 0.1 * np.cos(2 * np.pi * x / px)], -1) * NEUTRAL


def _run(rgb, clip=None):
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    if clip is not None:
        cfa.clipped[clip] = True
    g = guide_rgb(cfa); nv = np.full(cfa.v.shape, 1e-6)
    return cfa, fuse(cfa, find_matches(*match_guide(g, nv)), g, nv)


def test_odd_period_reconstructs_rgb():
    rgb = _periodic_rgb(); cfa, (out, cov) = _run(rgb)
    truth = rgb / NEUTRAL
    assert np.median(cov[16:-16, 16:-16]) > 0.8
    assert np.abs(out - truth)[16:-16, 16:-16].mean() < 0.01


def test_even_period_gives_no_colour_coverage():
    rgb = _periodic_rgb(px=8, py=10); _, (_, cov) = _run(rgb)
    assert np.median(cov[16:-16, 16:-16]) < 0.2


def test_own_sample_reproduced_when_copies_agree():
    rgb = _periodic_rgb(); cfa, (out, _) = _run(rgb)
    cm = colour_map(cfa.pattern, cfa.v.shape); u = wb_domain(cfa)
    own = np.take_along_axis(out, cm[..., None], -1)[..., 0]
    assert np.abs(own - u)[16:-16, 16:-16].max() < 0.02


def test_hue_repeat_not_fused_across_hues():
    rgb = SCENES["hue_repeat"](0)[:128, 192:320]   # straddles the hue boundary at column 64
    cfa, (out, _) = _run(rgb)
    truth = rgb / NEUTRAL
    hue = lambda a: a / a.sum(-1, keepdims=True)
    assert np.abs(hue(out) - hue(truth))[16:-16, 16:48].mean() < 0.02
    assert np.abs(hue(out) - hue(truth))[16:-16, 80:-16].mean() < 0.02


def test_clipped_samples_are_not_fused_as_data():
    # A clipped strip holds wrong values (twice the brightest photosite).
    # Copies from it land next to the strip; with the clip mask honoured they
    # add nothing. Sites there then average fewer copies, which moves them by
    # ~0.01; letting the corrupt values in would move them by ~1. Matches and
    # guide are shared, so only fusion is tested.
    rgb = _periodic_rgb()
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    g = guide_rgb(cfa); nv = np.full(cfa.v.shape, 1e-6)
    m = find_matches(*match_guide(g, nv))
    clean, _ = fuse(cfa, m, g, nv)
    cfa.v[:, :40] = cfa.v.max() * 2; cfa.clipped[:, :40] = True
    hit, _ = fuse(cfa, m, g, nv)
    assert np.abs(hit - clean)[16:-16, 40:86].max() < 0.05
