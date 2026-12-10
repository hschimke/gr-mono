"""Rust-vs-Python parity for the three round-2 experimental modes:
pixel-mdl, pixel-photon, and pixel-hdr on real GR IV crops via `cfa_npy`."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from moire.cfa import load_dump
from moire.ideas.hdr_clip import hdr_clip_method
from moire.ideas.mdl import mdl_method
from moire.ideas.photon import photon_method

ROOT = Path(__file__).resolve().parents[3]
CROPS_DIR = Path(__file__).resolve().parents[1] / "data" / "crops"
REAL_CROPS = [
    ("R0000486_foliage", "R0000486"),
    ("R0000508_taillights", "R0000508"),
    ("R0000523_stripes", "R0000523"),
]


def _run_cfa_npy(cfas) -> list[dict[str, np.ndarray]]:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        stems = []
        for i, cfa in enumerate(cfas):
            stem = f"c{i}"
            stems.append(stem)
            np.save(d / f"{stem}_v.npy", np.ascontiguousarray(cfa.v, dtype="<f4"))
            np.save(d / f"{stem}_clip.npy", np.ascontiguousarray(cfa.clipped, dtype="|u1"))
            (d / f"{stem}.json").write_text(
                f'{{"pattern": {cfa.pattern.tolist()}, "neutral": {cfa.neutral.tolist()}}}'
            )
        bin_path = ROOT / "target" / "release" / "examples" / "cfa_npy"
        if not bin_path.exists():
            subprocess.run(
                ["cargo", "build", "--release", "-p", "grmono", "--example", "cfa_npy"],
                cwd=ROOT, check=True,
            )
        subprocess.run([str(bin_path), str(d), *stems], cwd=ROOT, check=True)
        out = []
        for stem in stems:
            out.append({
                "mdl": np.load(d / f"{stem}_rmdl.npy").astype(np.float64),
                "photon": np.load(d / f"{stem}_rph.npy").astype(np.float64),
                "hdr": np.load(d / f"{stem}_rhdr.npy").astype(np.float64),
            })
        return out


@pytest.mark.skipif(not (CROPS_DIR / "R0000486_foliage").exists(), reason="no dumped crops")
def test_rust_round2_modes_match_python_on_real_crops():
    cfas = [load_dump(CROPS_DIR / folder, stem) for folder, stem in REAL_CROPS]
    rust_outs = _run_cfa_npy(cfas)
    for (folder, _), cfa, r in zip(REAL_CROPS, cfas, rust_outs):
        py_mdl = np.minimum(mdl_method(cfa, lam_c=0.002, step=0.08), 1.0)
        py_ph = np.minimum(photon_method(cfa, sig_boost=8.0, cv_min=0.02), 1.0)
        py_hdr = np.minimum(hdr_clip_method(cfa, steps=32, neutral_pull=0.05), 1.0)

        err_mdl = float(np.abs(py_mdl - r["mdl"]).max())
        err_ph = float(np.abs(py_ph - r["photon"]).max())
        err_hdr = float(np.abs(py_hdr - r["hdr"]).max())

        assert err_mdl < 2e-3, f"{folder} mdl max err {err_mdl:.2e}"
        assert err_ph < 2e-3, f"{folder} photon max err {err_ph:.2e}"
        assert err_hdr < 2e-3, f"{folder} hdr max err {err_hdr:.2e}"
