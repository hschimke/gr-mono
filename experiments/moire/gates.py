"""Run the gates: cheap measurements of each idea's premise.

    uv run python gates.py [ca glow noise palette spectral grain]

Each runs under a 2 minute budget and appends to results/gates.csv:
time, idea, alive, value, threshold, detail_json."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from moire import budget

HERE = Path(__file__).parent
CSV = HERE / "results" / "gates.csv"
LIMIT = 120


def _gates():
    from moire.gates import (ca, diffraction, fisherrao, glow, hankel,
                             hdr_clip, isophote, kspace, mdl, noise, palette,
                             photon, selfboot, uot)
    g = {
        "ca": [ca.gate], "glow": [glow.gate], "noise": [noise.gate], "palette": [palette.gate],
        "hdr_clip": [hdr_clip.gate], "diffraction": [diffraction.gate],
        "photon": [photon.gate], "kspace": [kspace.gate],
        "fisherrao": [fisherrao.gate], "isophote": [isophote.gate],
        "selfboot": [selfboot.gate], "hankel": [hankel.gate],
        "mdl": [mdl.gate], "uot": [uot.gate],
    }
    try:
        from moire.gates import grain, spectral
        g["spectral"] = [spectral.gate_tone, spectral.gate_feasible]
        g["grain"] = [grain.gate]
    except ImportError:
        pass
    return g


def _record(row) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "a", newline="") as f:
        csv.writer(f).writerow(row)


def main(names) -> None:
    gates = _gates()
    for name in names or list(gates):
        for fn in gates[name]:
            res, secs, timed_out = budget.run(fn, LIMIT)
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            if timed_out:
                _record([now, f"{name}:{fn.__name__}", 0, "nan", "nan", json.dumps({"timeout_s": LIMIT})])
                print(f"{name:<10} TIMEOUT after {LIMIT} s")
                continue
            _record([now, res.idea, int(res.alive), f"{res.value:.4g}", f"{res.threshold:.4g}",
                     json.dumps(res.detail, default=float)])
            print(f"{res.idea:<18} {'ALIVE' if res.alive else 'KILLED':<7} value {res.value:.4g} "
                  f"(threshold {res.threshold:.4g})  {secs:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
