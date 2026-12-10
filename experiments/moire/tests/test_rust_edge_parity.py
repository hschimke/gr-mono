"""grmono's pixel-edge mode is method B, ported: same output on real crops.

Dumps come from `cargo run --release -p grmono --example dump_cfa -- <DNG>
data/parity/<name> y,x,h,w`, which runs pixel-edge on the crop alone."""
from pathlib import Path
import numpy as np
import pytest
from moire import diffusion
from moire.cfa import load_dump
from moire.diffusion import diffusion_method

PARITY = Path(__file__).parent.parent / "data" / "parity"
DUMPS = sorted(PARITY.glob("*/*_pe.npy")) if PARITY.exists() else []


@pytest.fixture(autouse=True)
def frozen_b(monkeypatch):
    monkeypatch.setattr(diffusion, "ITERS", 5)
    monkeypatch.setattr(diffusion, "KAPPA_MULT", 0.25)
    monkeypatch.setattr(diffusion, "OUTER", 1)


@pytest.mark.skipif(not DUMPS, reason="no parity dumps")
@pytest.mark.parametrize("pe", DUMPS, ids=lambda p: p.parent.name)
def test_rust_pixel_edge_matches_b(pe):
    stem = pe.name.removesuffix("_pe.npy")
    cfa = load_dump(pe.parent, stem)
    ours = np.minimum(diffusion_method(cfa), 1.0)
    rust = np.load(pe).astype(np.float64)
    err = np.abs(ours - rust)
    assert err.max() < 1e-4, f"max {err.max():.2e} at {np.unravel_index(err.argmax(), err.shape)}"
