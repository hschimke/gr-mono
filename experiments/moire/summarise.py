"""Summarise results/bench.csv: mean PSNR on the old six scenes, the four
repetitive ones and the two adversarial ones; false detail per scene; and
the self-burst targets against frozen B, each PASS or FAIL."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from moire.scenes import ADVERSARIAL_SCENES, OLD_SCENES, REPEAT_SCENES
from params import admissible

BENCH = Path(__file__).parent / "results" / "bench.csv"
SHOW = ["merge4_up", "pixel_local", "bilinear", "A_ratio", "D_dehum", "B_diffusion", "C_variational", "S_selfburst"]


def load(path=BENCH):
    psnr, fd = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(path)):
        psnr[r["method"], r["scene"]].append(float(r["psnr"]))
        fd[r["method"], r["scene"]].append(float(r["false_detail"]))
    return ({k: float(np.mean(v)) for k, v in psnr.items()}, {k: float(np.mean(v)) for k, v in fd.items()})


def group(table, method, scenes):
    return float(np.mean([table[method, s] for s in scenes]))


def main():
    P, F = load()
    methods = [m for m in SHOW if (m, OLD_SCENES[0]) in P]
    print(f"{'method':16s} {'old six':>8s} {'repeat':>8s} {'advers.':>8s}")
    for m in methods:
        print(f"{m:16s} {group(P, m, OLD_SCENES):8.2f} {group(P, m, REPEAT_SCENES):8.2f} "
              f"{group(P, m, ADVERSARIAL_SCENES):8.2f}")
    scenes = OLD_SCENES + REPEAT_SCENES + ADVERSARIAL_SCENES
    print("\nPSNR by scene")
    print(f"{'':16s}" + "".join(f"{s[:10]:>11s}" for s in scenes))
    for m in methods:
        print(f"{m:16s}" + "".join(f"{P[m, s]:11.2f}" for s in scenes))
    print("\nfalse detail by scene")
    print(f"{'':16s}" + "".join(f"{s[:10]:>11s}" for s in scenes))
    for m in methods:
        print(f"{m:16s}" + "".join(f"{F[m, s]:11.4f}" for s in scenes))

    s, b = "S_selfburst", "B_diffusion"
    if (s, OLD_SCENES[0]) not in P:
        sys.exit("no S_selfburst rows")
    rep = group(P, s, REPEAT_SCENES) - group(P, b, REPEAT_SCENES)
    old = group(P, s, OLD_SCENES) - group(P, b, OLD_SCENES)
    fd_s = {x: F[s, x] for x in scenes}
    fd_b = {x: F[b, x] for x in scenes}
    over = [x for x in scenes if fd_s[x] > max(1.1 * fd_b[x], fd_b[x] + 0.01)]
    print("\nTARGETS (S_selfburst vs frozen B)")
    print(f"  repetitive four: {rep:+.2f} dB (need >= +1.00)  {'PASS' if rep >= 1 else 'FAIL'}")
    print(f"  old six:         {old:+.2f} dB (need >= -0.20)  {'PASS' if old >= -0.2 else 'FAIL'}")
    print(f"  false detail:    {'PASS' if admissible(fd_s, fd_b) else 'FAIL'}"
          + (f" (over on {', '.join(over)})" if over else " (all twelve scenes)"))


if __name__ == "__main__":
    main()
