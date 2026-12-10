from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from moire.gates import diffraction, hdr_clip


def test_partial_clip_stats_counts_partial_vs_full():
    # 4 blocks: 1 unclipped, 1 G-only clipped (partial), 1 R+G clipped (partial), 1 all clipped (full)
    planes = np.zeros((4, 1, 4), dtype=np.float32)
    planes[:, 0, 0] = [0.2, 0.3, 0.3, 0.2]
    planes[:, 0, 1] = [0.5, 1.0, 1.0, 0.6]  # R and B unclipped -> partial
    planes[:, 0, 2] = [1.0, 1.0, 1.0, 0.4]  # B unclipped -> partial
    planes[:, 0, 3] = [1.0, 1.0, 1.0, 1.0]  # all clipped -> full
    clipped = np.array([[False, True, True, True]])
    pattern = np.array([[0, 1], [1, 2]])
    partial, total = hdr_clip.partial_clip_counts(planes, clipped, pattern)
    assert total == 3
    assert partial == 2


def _write_min_tiff_fnumber(path: Path, num: int, den: int) -> None:
    buf = bytearray()
    buf += b"II" + struct.pack("<HI", 42, 8)
    buf += struct.pack("<H", 1)
    buf += struct.pack("<HHII", 34665, 4, 1, 26)
    buf += struct.pack("<I", 0)
    buf += struct.pack("<H", 1)
    buf += struct.pack("<HHII", 33437, 5, 1, 44)
    buf += struct.pack("<I", 0)
    buf += struct.pack("<II", num, den)
    path.write_bytes(bytes(buf))


def test_read_fnumber_parses_exif_rational(tmp_path: Path):
    p = tmp_path / "test.dng"
    _write_min_tiff_fnumber(p, 80, 10)
    assert diffraction.read_fnumber(p) == pytest.approx(8.0)


def test_neutral_br_sharpness_ratio_detects_blurrier_red():
    from scipy.ndimage import gaussian_filter

    yy, xx = np.mgrid[0:64, 0:64]
    base = 0.2 + 0.6 * (xx >= 32).astype(np.float64)
    r = gaussian_filter(base, 1.5)
    g = gaussian_filter(base, 1.0)
    b = gaussian_filter(base, 0.5)
    ratio = diffraction.neutral_br_sharpness(r, g, b)
    assert ratio > 1.25
