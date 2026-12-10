"""Real-data dumps: block planes of the 30 GR IV samples, and the nine crops."""
import json
from pathlib import Path

import numpy as np
import pytest

from moire.cfa import load_blocks, load_dump

DATA = Path(__file__).parent.parent / "data"
BLOCKS = sorted((DATA / "blocks").glob("*_blocks.npy"))


@pytest.mark.skipif(not BLOCKS, reason="run dump_real.py first")
def test_blocks_match_full_dump():
    planes, clipped, meta = load_blocks(DATA / "blocks" / "R0000508_blocks.npy")
    crop = load_dump(DATA / "crops" / "R0000508_plate", "R0000508")
    y, x, h, w = json.loads((DATA / "crops/R0000508_plate/R0000508.json").read_text())["crop"]
    vb = crop.v.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)
    np.testing.assert_allclose(planes[:, y // 2:(y + h) // 2, x // 2:(x + w) // 2], vb, atol=2e-3)
    assert meta["pattern"] == [[0, 1], [1, 2]]
    assert clipped.shape == planes.shape[1:]


def test_all_samples_dumped():
    assert len(BLOCKS) == 30
