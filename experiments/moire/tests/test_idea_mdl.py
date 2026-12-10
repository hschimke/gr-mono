from __future__ import annotations

from moire import invariants
from moire.cases import baseline, case
from moire.ideas.mdl import mdl_method
from moire.metrics import psnr


def test_mdl_invariants():
    fails = {k: v for k, v in invariants.check(mdl_method).items() if v}
    assert not fails, fails


def test_mdl_preserves_256_zoneplate_and_grey_ramps():
    c = case("zoneplate_colour", 2, None, 256)
    out = mdl_method(c.cfa).clip(max=1.0)
    ref = baseline("rust_pixel_edge", "zoneplate_colour", 2, None, 256).clip(max=1.0)
    assert psnr(out, c.truth.clip(max=1.0)) >= psnr(ref, c.truth.clip(max=1.0)) - 0.1
    cg = case("grey_ramps", 2, None, 256)
    assert psnr(mdl_method(cg.cfa).clip(max=1.0), cg.truth.clip(max=1.0)) > 60.0
