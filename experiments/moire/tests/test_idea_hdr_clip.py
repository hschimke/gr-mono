from __future__ import annotations

import numpy as np

from moire import invariants
from moire.cases import case
from moire.ideas.hdr_clip import hdr_clip_method
from moire.metrics import false_detail, psnr_masked


def test_hdr_clip_invariants():
    fails = {k: v for k, v in invariants.check(hdr_clip_method, hdr_clip=True).items() if v}
    assert not fails, fails


def test_hdr_clip_recovers_partially_clipped_headroom():
    c = case("clipped_highlights", 0, None, 128)
    out = hdr_clip_method(c.cfa, steps=32, neutral_pull=0.05)
    m = c.masks["partial_clip"]
    assert psnr_masked(out, c.truth, m) > 22.0


def test_hdr_clip_noisy_false_detail_stays_admissible():
    from moire.cases import baseline
    fds, refs = [], []
    for iso in (None, 400):
        c = case("clipped_highlights", 0, iso, 128)
        out = hdr_clip_method(c.cfa, steps=32, neutral_pull=0.05)
        ref = baseline("rust_pixel_edge", "clipped_highlights", 0, iso, 128)
        fds.append(false_detail(out, c.truth))
        refs.append(false_detail(ref, c.truth))
    fd_ref = sum(refs) / len(refs)
    assert sum(fds) / len(fds) <= max(1.1 * fd_ref, fd_ref + 0.01)
