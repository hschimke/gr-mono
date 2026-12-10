"""Gates: cheap measurements of each idea's premise, run before any method
is built. Each returns a GateResult; gates.py runs them under a 2 minute
budget and records them in results/gates.csv."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass
class GateResult:
    idea: str
    alive: bool
    value: float
    threshold: float
    detail: dict = field(default_factory=dict)


def block_files() -> list[Path]:
    return sorted((DATA / "blocks").glob("*_blocks.npy"))


def channel_planes(planes: np.ndarray, pattern) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R, mean G and B block planes from the four positions in pattern order."""
    p = np.asarray(pattern).reshape(4)
    r = planes[p == 0].mean(0)
    g = planes[p == 1].mean(0)
    b = planes[p == 2].mean(0)
    return r, g, b
