from pathlib import Path
import numpy as np
import pytest
from moire.cfa import load_dump, rust_pixel_local
from moire.compose import compose
from moire.baselines import pixel_local
from moire.scenes import mosaic, NEUTRAL

RGGB = np.array([[0, 1], [1, 2]])
DATA = Path(__file__).parent.parent / "data"


def test_compose_with_true_carriers_is_exact():
    rgb = np.random.default_rng(0).random((16, 20, 3)) * 0.8
    for w in ([1, 1, 1], [1, 0.1, 0.02]):
        cfa, truth = mosaic(rgb, RGGB, NEUTRAL, np.array(w, float), None, 0)
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        np.testing.assert_allclose(compose(cfa, (R - 2 * G + B) / 4, (R - B) / 2), truth, atol=1e-12)


@pytest.mark.skipif(not (DATA / "R0000508_v.npy").exists(), reason="no dump")
def test_pixel_local_matches_rust_dump():
    from dataclasses import replace
    cfa = load_dump(DATA, "R0000508")
    rust = rust_pixel_local(DATA, "R0000508")
    if cfa.v.shape[0] > 1024:  # full-frame dump: compare a 512 crop
        sl = (slice(2000, 2512), slice(3000, 3512))
        cfa = replace(cfa, v=cfa.v[sl], clipped=cfa.clipped[sl])
        rust = rust[sl]
    ours = np.minimum(pixel_local(cfa), 1.0)
    b = 12
    assert np.abs(ours - rust)[b:-b, b:-b].max() < 1e-4


def test_pixel_local_flat_saturated_colour_equals_truth():
    rgb = np.ones((32, 32, 3)) * np.array([0.6, 0.3, 0.1])
    cfa, truth = mosaic(rgb, RGGB, NEUTRAL, np.ones(3), None, 0)
    # The fade toward the WB gain near the 1/4096 floor costs ~4e-6 on dim sites.
    np.testing.assert_allclose(pixel_local(cfa), truth, atol=1e-5)
