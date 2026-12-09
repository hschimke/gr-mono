"""Synthetic benchmark on the reporting seeds (2-4), never used for tuning.
Writes results/bench.csv."""
from __future__ import annotations

import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from params import apply_tuned
from moire.metrics import band_retention, false_detail, grid_err, psnr
from moire.scenes import NEUTRAL, SCENES, mosaic

RGGB = np.array([[0, 1], [1, 2]])
SEEDS = (2, 3, 4)
ISOS = (None, 4000, 400)
OUT = Path(__file__).parent / "results"


def run_case(args):
    apply_tuned()
    from moire.registry import METHODS

    scene, seed, iso, only = args
    cfa, t = mosaic(SCENES[scene](seed), RGGB, NEUTRAL, np.ones(3), iso, 1000 + seed)
    rows = []
    for name, fn in METHODS.items():
        if only and name not in only:
            continue
        t0 = time.time()
        o = fn(cfa)
        dt = time.time() - t0
        b = band_retention(o, t)
        rows.append([scene, seed, iso or "none", name, psnr(o, t), b["low"], b["mid"], b["high"],
                     b["nyq"], grid_err(o, t), false_detail(o, t), dt])
    print(scene, seed, iso, "done", flush=True)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    print("tuned:", apply_tuned())
    import sys
    only = set(sys.argv[1:])
    jobs = [(s, seed, iso, only) for s in SCENES for seed in SEEDS for iso in ISOS]
    with Pool(8) as pool:
        results = pool.map(run_case, jobs, chunksize=1)
    old = []
    if only and (OUT / "bench.csv").exists():
        # Partial run: keep every other method's rows.
        with open(OUT / "bench.csv") as f:
            old = [r for r in list(csv.reader(f))[1:] if r[3] not in only]
    with open(OUT / "bench.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerows([])
        w.writerow(["scene", "seed", "iso", "method", "psnr", "band_low", "band_mid", "band_high",
                    "band_nyq", "grid_err", "false_detail", "seconds"])
        w.writerows(old)
        for rows in results:
            for r in rows:
                w.writerow([f"{x:.5g}" if isinstance(x, float) else x for x in r])


if __name__ == "__main__":
    main()
