"""grmono's current full-size modes, run on any Cfa through the `cfa_npy`
example: colour-aware pixel-local and pixel-edge, at Rust speed."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .cfa import Cfa

ROOT = Path(__file__).resolve().parents[3]
BIN = ROOT / "target" / "release" / "examples" / "cfa_npy"


def ensure_built() -> Path:
    if not BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "grmono", "--example", "cfa_npy"],
                       cwd=ROOT, check=True, capture_output=True)
    return BIN


def rust_modes(cfas: list[Cfa]) -> list[dict[str, np.ndarray]]:
    """One process call for the whole list. Outputs are clamped at 1, as
    grmono writes them."""
    ensure_built()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        stems = []
        for i, cfa in enumerate(cfas):
            s = f"c{i}"
            np.save(d / f"{s}_v.npy", np.ascontiguousarray(cfa.v, dtype="<f4"))
            np.save(d / f"{s}_clip.npy", np.ascontiguousarray(cfa.clipped, dtype=np.uint8))
            (d / f"{s}.json").write_text(json.dumps({
                "pattern": np.asarray(cfa.pattern).tolist(),
                "neutral": [float(x) for x in cfa.neutral]}))
            stems.append(s)
        subprocess.run([BIN, d, *stems], check=True, capture_output=True)
        return [{"rust_pixel_local": np.load(d / f"{s}_rpl.npy").astype(np.float64),
                 "rust_pixel_edge": np.load(d / f"{s}_rpe.npy").astype(np.float64)} for s in stems]
