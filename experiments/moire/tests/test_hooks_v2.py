from __future__ import annotations

import numpy as np

from moire import invariants
from moire.baselines import merge4_up
from moire.cases import case


def test_clipped_highlights_case_has_partial_clip_mask_and_unclamped_truth():
    c = case("clipped_highlights", 0, None, 128)
    assert c.clamp is False
    assert "partial_clip" in c.masks
    assert c.masks["partial_clip"].sum() > 200
    assert float(c.truth.max()) > 1.15


def test_hdr_clip_invariant_passes_on_clean_method():
    res = invariants.check(merge4_up, hdr_clip=True)
    assert res["clip_rule"] is None
