from __future__ import annotations

from moire import invariants
from moire.cases import baseline, case
from moire.ideas.photon import photon_method
from moire.metrics import psnr


def test_photon_invariants():
    fails = {k: v for k, v in invariants.check(photon_method).items() if v}
    assert not fails, fails


def test_photon_improves_noisy_red_light():
    c = case("red_light", 0, 400, 128)
    out = photon_method(c.cfa)
    ref = baseline("rust_pixel_edge", "red_light", 0, 400, 128)
    assert psnr(out.clip(max=1.0), c.truth.clip(max=1.0)) >= psnr(ref.clip(max=1.0), c.truth.clip(max=1.0))


def test_photon_preserves_256_zoneplate_at_moderate_noise():
    c = case("zoneplate_colour", 2, 4000, 256)
    out = photon_method(c.cfa)
    ref = baseline("rust_pixel_edge", "zoneplate_colour", 2, 4000, 256)
    assert psnr(out.clip(max=1.0), c.truth.clip(max=1.0)) >= psnr(ref.clip(max=1.0), c.truth.clip(max=1.0)) - 0.5
