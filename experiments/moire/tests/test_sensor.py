"""Synthetic spectral sensor: Bayer curves, a Monochrome curve and lights."""
import json
from pathlib import Path

import numpy as np

from moire.spectral import sensor

DATA = Path(__file__).parent.parent / "data"


def test_basis_partition_of_unity():
    np.testing.assert_allclose(sensor.basis().sum(0), 1, atol=1e-9)


def test_realism_wb_against_gr_iv():
    metas = [json.loads(p.read_text()) for p in (DATA / "blocks").glob("*.json")]
    med = np.median([np.array(m["neutral"]) / max(m["neutral"]) for m in metas], 0)
    np.testing.assert_allclose(sensor.neutral(sensor.LIGHTS["d65"]), med, rtol=0.10)


def test_sodium_collapses_colour():
    rng = np.random.default_rng(0)
    refl = rng.uniform(0, 1, (200, 8)) @ sensor.basis()
    rgb = sensor.response(refl, sensor.LIGHTS["sodium"])[:, :3]
    chroma = rgb / rgb.sum(1, keepdims=True)
    assert chroma.std(0).max() < 0.01


def test_white_response_scaling_and_photon_ratio():
    white = np.ones(sensor.WL.size)
    r = sensor.response(white, sensor.LIGHTS["d65"])
    assert abs(r[:3].max() - 1) < 1e-12
    assert 1.5 < sensor.photon_ratio(sensor.LIGHTS["d65"]) < 4
