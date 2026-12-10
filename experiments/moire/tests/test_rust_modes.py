"""grmono's current modes run from Python on any Cfa, via the cfa_npy example."""
from pathlib import Path

import numpy as np
import pytest

from moire.baselines import merge4_up
from moire.cfa import load_dump
from moire.rust import rust_modes
from moire.scenes import NEUTRAL, mosaic

RGGB = np.array([[0, 1], [1, 2]])
DATA = Path(__file__).parent.parent / "data"


def test_flat_grey_is_merge4():
    cfa, _ = mosaic(np.ones((64, 64, 3)) * 0.4 * NEUTRAL, RGGB, NEUTRAL, np.ones(3), None, 0)
    (r,) = rust_modes([cfa])
    for k in ("rust_pixel_local", "rust_pixel_edge"):
        np.testing.assert_allclose(r[k], np.minimum(merge4_up(cfa), 1), atol=2e-4)


@pytest.mark.skipif(not (DATA / "crops").exists(), reason="run dump_real.py")
def test_quantisation_round_trip_matches_dump():
    d = DATA / "crops" / "R0000508_plate"
    cfa = load_dump(d, "R0000508")
    (r,) = rust_modes([cfa])
    want = np.load(d / "R0000508_pl.npy")
    err = np.abs(r["rust_pixel_local"] - want)[16:-16, 16:-16]
    # 20 sites along one row segment of this dark night crop differ by up to
    # 0.03 from the whole-frame run (see the plan ledger); everything else
    # agrees, so the quantisation round trip itself is harmless.
    assert (err > 1e-3).mean() < 1e-3
    assert np.median(err) < 1e-5


def test_batch_keeps_order():
    a, _ = mosaic(np.ones((32, 32, 3)) * 0.2 * NEUTRAL, RGGB, NEUTRAL, np.ones(3), None, 0)
    b, _ = mosaic(np.ones((32, 48, 3)) * 0.5 * NEUTRAL, RGGB, NEUTRAL, np.ones(3), None, 0)
    ra, rb = rust_modes([a, b])
    assert ra["rust_pixel_local"].shape == (32, 32) and rb["rust_pixel_local"].shape == (32, 48)
    assert rb["rust_pixel_local"].mean() > ra["rust_pixel_local"].mean()
