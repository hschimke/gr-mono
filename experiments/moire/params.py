"""Apply the tuned parameters (best mean PSNR per method in
results/tuning.csv, training seeds only) to the method modules.

S_selfburst rows carry two more columns, `admissible` (0/1) and the worst
scene's false-detail ratio to B; S takes the best-PSNR admissible row, or,
if none is admissible, the row with the lowest worst ratio."""
from __future__ import annotations

import ast
import csv
from pathlib import Path

from moire import dehum, diffusion, hybrid, variational
from moire.selfburst import fuse as selfburst_fuse

MODULES = {"D_dehum": dehum, "B_diffusion": diffusion, "C_variational": variational, "H_hybrid": hybrid, "H_edge_only": hybrid,
           "S_selfburst": selfburst_fuse}


def admissible(fd: dict[str, float], fd_b: dict[str, float]) -> bool:
    """False detail no more than max(1.1 × B, B + 0.01) on every scene."""
    return all(fd[s] <= max(1.1 * fd_b[s], fd_b[s] + 0.01) for s in fd_b)


def _parse(params: str) -> dict:
    return ast.literal_eval(params.replace("inf", "1e999"))


def apply_tuned(path: Path = Path(__file__).parent / "results" / "tuning.csv") -> dict:
    best: dict[str, tuple[float, dict]] = {}
    if not path.exists():
        return {}
    s_rows = []
    with open(path) as f:
        for label, params, p, *rest in csv.reader(f):
            p = float(p)
            if label == "S_selfburst":
                s_rows.append((int(rest[2]), p, float(rest[3]), _parse(params)))
                continue
            if label not in best or p > best[label][0]:
                best[label] = (p, _parse(params))
    if s_rows:
        ok = [r for r in s_rows if r[0]]
        if ok:
            r = max(ok, key=lambda r: r[1])
        else:
            r = min(s_rows, key=lambda r: r[2])
            print("warning: no admissible S_selfburst row; using the lowest false-detail ratio")
        best["S_selfburst"] = (r[1], r[3])
    for label, (_, params) in best.items():
        for k, v in params.items():
            setattr(MODULES[label], k, v)
    return {k: v[1] for k, v in best.items()}
