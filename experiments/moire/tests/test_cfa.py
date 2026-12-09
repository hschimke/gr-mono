import json
import numpy as np
import pytest
from moire.cfa import Cfa, carriers, m_white, alpha_beta, load_dump

PHASES = {
    "RGGB": [[0, 1], [1, 2]],
    "GRBG": [[1, 0], [2, 1]],
    "GBRG": [[1, 2], [0, 1]],
    "BGGR": [[2, 1], [1, 0]],
}


@pytest.mark.parametrize("name", PHASES)
def test_carrier_identity(name):
    rng = np.random.default_rng(1)
    rgb = rng.random((10, 12, 3))
    pat = np.array(PHASES[name])
    yy, xx = np.mgrid[0:10, 0:12]
    v = np.take_along_axis(rgb, pat[yy % 2, xx % 2][..., None], 2)[..., 0]
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    L, C1, C2 = (R + 2 * G + B) / 4, (R - 2 * G + B) / 4, (R - B) / 2
    s1, s2 = carriers(pat, v.shape)
    np.testing.assert_allclose(v, L + C1 * s1 + C2 * s2, atol=1e-12)


def test_m_white_matches_rust_formula():
    cfa = Cfa(np.zeros((2, 2)), np.array(PHASES["RGGB"]), np.array([0.5, 1, 0.7]),
              np.zeros((2, 2), bool), np.array([1.0, 1, 1]))
    assert m_white(cfa) == pytest.approx((0.5 + 1 + 0.7) / 3)


def test_alpha_beta():
    assert alpha_beta(np.array([1.0, 1, 1])) == pytest.approx((1 / 3, 0))


def test_load_dump_roundtrip(tmp_path):
    v = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
    np.save(tmp_path / "X_v.npy", v)
    np.save(tmp_path / "X_clip.npy", (v > 0.9).astype(np.uint8))
    np.save(tmp_path / "X_pl.npy", v * 2)
    (tmp_path / "X.json").write_text(json.dumps(
        {"pattern": [[0, 1], [1, 2]], "neutral": [0.4, 1, 0.5], "black": [[0, 0], [0, 0]],
         "white": 100, "crop": [0, 0, 3, 4]}))
    cfa = load_dump(tmp_path, "X")
    np.testing.assert_array_equal(cfa.v, v.astype(np.float64))
    assert cfa.clipped.sum() == 1 and cfa.clipped.dtype == bool
    np.testing.assert_array_equal(cfa.weights, [1, 1, 1])
