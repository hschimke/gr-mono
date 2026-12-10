"""Gate for idea 7: how much of today's error is a periodic grid?"""
from __future__ import annotations

import numpy as np

from . import GateResult

GATE = 0.20


def gate() -> GateResult:
    from ..cases import baseline, case, warm
    from ..metrics import carrier_share
    from ..scenes import OLD_SCENES
    warm(list(OLD_SCENES), [0], [None, 400], 128)
    per = {}
    for m in ("rust_pixel_local", "B_diffusion"):
        shares = {}
        for s in OLD_SCENES:
            vals = []
            for iso in (None, 400):
                c = case(s, 0, iso, 128)
                vals.append(carrier_share(np.minimum(baseline(m, s, 0, iso, 128), 1), np.minimum(c.truth, 1)))
            shares[s] = float(np.mean(vals))
        per[m] = {"mean": float(np.mean(list(shares.values()))), "scenes": shares}
    value = max(v["mean"] for v in per.values())
    return GateResult("grain", value >= GATE, value, GATE, per)
