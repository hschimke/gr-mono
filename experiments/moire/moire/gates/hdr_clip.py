"""Gate 9a: how many clipped 2x2 blocks on real GR IV frames still have at
least one unclipped colour channel?"""
from __future__ import annotations

import numpy as np

from ..cfa import load_blocks
from . import GateResult, block_files

THRESHOLD = 0.25
CLIP_LEVEL = 0.999
MIN_CLIPPED_BLOCKS = 10


def partial_clip_counts(planes: np.ndarray, clipped: np.ndarray, pattern) -> tuple[int, int]:
    """Return (partially_clipped_blocks, total_clipped_blocks). A clipped block
    is partial if at least one of the 3 RGB channels has an unclipped site."""
    total = int(clipped.sum())
    if total == 0:
        return 0, 0
    p = np.asarray(pattern).reshape(4)
    is_clip = planes >= CLIP_LEVEL
    ch_all_clip = np.stack([is_clip[p == c].all(axis=0) for c in (0, 1, 2)], axis=0)
    has_unclipped_ch = (~ch_all_clip).any(axis=0)
    partial = int((clipped & has_unclipped_ch).sum())
    return partial, total


def gate() -> GateResult:
    files = block_files()
    shares = []
    per_frame = {}
    for f in files:
        planes, clipped, meta = load_blocks(f)
        partial, total = partial_clip_counts(planes, clipped, meta["pattern"])
        if total >= MIN_CLIPPED_BLOCKS:
            share = partial / total
            shares.append(share)
            per_frame[f.stem.removesuffix("_blocks")] = {
                "partial": partial, "total": total, "share": round(share, 4),
            }
    med = float(np.median(shares)) if shares else 0.0
    return GateResult(
        idea="9a_hdr_clip",
        alive=med >= THRESHOLD,
        value=med,
        threshold=THRESHOLD,
        detail={"frames_with_clip": len(shares), "total_frames": len(files),
                "min_share": float(min(shares)) if shares else 0.0,
                "max_share": float(max(shares)) if shares else 0.0,
                "per_frame": per_frame},
    )
