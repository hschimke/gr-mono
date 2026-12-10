"""Shared data model: a normalised Bayer mosaic and the carrier identity.

Every photosite obeys v = L + C1*s1 + C2*s2 with L = (R+2G+B)/4,
C1 = (R-2G+B)/4, C2 = (R-B)/2. s1 is +1 on R and B sites, -1 on G (the
(pi,pi) carrier); s2 is +1 on R, -1 on B, 0 on G (the (pi,0)+(0,pi) pair).
Outputs everywhere are in merge 4 units before the clamp.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

R, G, B = 0, 1, 2


@dataclass
class Cfa:
    v: np.ndarray        # (H, W) float64 normalised photosites, may be < 0
    pattern: np.ndarray  # (2, 2) int, 0=R 1=G 2=B, indexed [row%2][col%2]
    neutral: np.ndarray  # (3,) AsShotNeutral
    clipped: np.ndarray  # (H, W) bool
    weights: np.ndarray  # (3,)
    # Known noise model (a, b): var = a + b*v in normalised units, as a DNG's
    # NoiseProfile would give it. None when unknown (real crops): estimate it.
    noise: tuple[float, float] | None = None

    def with_weights(self, w) -> "Cfa":
        return replace(self, weights=np.asarray(w, float))


def colour_map(pattern: np.ndarray, shape) -> np.ndarray:
    """(H, W) int map of which colour sits at each photosite."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return np.asarray(pattern)[yy % 2, xx % 2]


def carriers(pattern: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    c = colour_map(pattern, shape)
    s1 = np.where(c == G, -1.0, 1.0)
    s2 = np.where(c == R, 1.0, np.where(c == B, -1.0, 0.0))
    return s1, s2


def m_white(cfa: Cfa) -> float:
    n = cfa.neutral / cfa.neutral.max()
    return float(cfa.weights @ n / cfa.weights.sum())


def alpha_beta(weights: np.ndarray) -> tuple[float, float]:
    wr, wg, wb = weights
    s = wr + wg + wb
    return (wr - wg + wb) / s, (wr - wb) / s


def load_dump(dir: Path, stem: str, weights=(1.0, 1.0, 1.0)) -> Cfa:
    dir = Path(dir)
    meta = json.loads((dir / f"{stem}.json").read_text())
    return Cfa(
        v=np.load(dir / f"{stem}_v.npy").astype(np.float64),
        pattern=np.array(meta["pattern"], int),
        neutral=np.array(meta["neutral"], float),
        clipped=np.load(dir / f"{stem}_clip.npy").astype(bool),
        weights=np.asarray(weights, float),
    )


def rust_pixel_local(dir: Path, stem: str) -> np.ndarray:
    return np.load(Path(dir) / f"{stem}_pl.npy").astype(np.float64)


def load_blocks(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """A `dump_cfa --blocks` file: (planes (4, by, bx) float32 in pattern
    order, clipped (by, bx) bool, the json metadata)."""
    path = Path(path)
    a = np.load(path)
    meta = json.loads(path.with_name(path.name.removesuffix("_blocks.npy") + ".json").read_text())
    return a[:4].astype(np.float32), a[4] > 0.5, meta
