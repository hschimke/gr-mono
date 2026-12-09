"""Apply the tuned parameters (best mean PSNR per method in
results/tuning.csv, training seeds only) to the method modules."""
from __future__ import annotations

import ast
import csv
from pathlib import Path

from moire import dehum, diffusion, variational

MODULES = {"D_dehum": dehum, "B_diffusion": diffusion, "C_variational": variational}


def apply_tuned(path: Path = Path(__file__).parent / "results" / "tuning.csv") -> dict:
    best: dict[str, tuple[float, dict]] = {}
    if not path.exists():
        return {}
    with open(path) as f:
        for label, params, p, *_ in csv.reader(f):
            p = float(p)
            if label not in best or p > best[label][0]:
                best[label] = (p, ast.literal_eval(params))
    for label, (_, params) in best.items():
        for k, v in params.items():
            setattr(MODULES[label], k, v)
    return {k: v[1] for k, v in best.items()}
