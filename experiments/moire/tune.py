"""Tune B, C and D on the training seeds (0 and 1) only; the benchmark
reports on seeds 2-4. Objective: mean PSNR over scenes and noise levels, on
256x256 centre crops. Writes results/tuning.csv and prints the winners."""
from __future__ import annotations

import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

from moire import dehum, diffusion, hybrid, variational
from moire.metrics import false_detail, psnr
from moire.scenes import NEUTRAL, OLD_SCENES, SCENES, mosaic

RGGB = np.array([[0, 1], [1, 2]])
OUT = Path(__file__).parent / "results"


def cases(seeds, isos, n=256, scenes=OLD_SCENES):
    # B, C, D and H were tuned on the original six scenes; the repetitive and
    # adversarial ones came later and must not leak into their sweeps.
    for name in scenes:
        fn = SCENES[name]
        for seed in seeds:
            rgb = fn(seed)
            o = (rgb.shape[0] - n) // 2
            rgb = rgb[o:o + n, o:o + n]
            for iso in isos:
                yield name, seed, iso, mosaic(rgb, RGGB, NEUTRAL, np.ones(3), iso, 100 + seed)


def _c_case(args):
    from params import apply_tuned
    apply_tuned()  # B's tuned settings seed C in worker processes too
    lam, mu, (cfa, t) = args
    o = variational.variational_method(cfa, lam, mu, 300)
    return psnr(o, t), false_detail(o, t)


def score(method, cs):
    if method == "C300":  # same iterations as the benchmark, in parallel
        from multiprocessing import Pool
        with Pool(10) as pool:
            res = pool.map(_c_case, [(variational.LAM_TV, variational.MU_C, c[-1]) for c in cs])
        return float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res]))
    ps, fds = [], []
    for *_, (cfa, t) in cs:
        o = method(cfa)
        ps.append(psnr(o, t)); fds.append(false_detail(o, t))
    return float(np.mean(ps)), float(np.mean(fds))


def sweep(label, module, grid, method, cs, writer):
    best = None
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        for k, v in zip(keys, vals):
            setattr(module, k, v)
        t0 = time.time()
        p, fd = score(method, cs)
        row = {"method": label, **dict(zip(keys, vals)), "psnr": round(p, 3), "fd": round(fd, 4),
               "seconds": round(time.time() - t0, 1)}
        writer.writerow([label, repr(dict(zip(keys, vals))), row["psnr"], row["fd"], row["seconds"]])
        print(row, flush=True)
        if best is None or p > best[0]:
            best = (p, dict(zip(keys, vals)))
    for k, v in best[1].items():
        setattr(module, k, v)
    print(f"BEST {label}: {best}", flush=True)
    return best


def _s_case(args):
    """One full 512² case for the self-burst sweep (runs in a worker)."""
    from params import apply_tuned
    from moire.diffusion import diffusion_method
    from moire.selfburst import fuse
    from moire.selfburst.method import selfburst_method
    apply_tuned()  # B as frozen; S's own settings are overridden below
    name, seed, iso, settings = args
    cfa, t = mosaic(SCENES[name](seed), RGGB, NEUTRAL, np.ones(3), iso, 100 + seed)
    if settings is None:
        o = diffusion_method(cfa)
    else:
        for k, v in settings.items():
            setattr(fuse, k, v)
        o = selfburst_method(cfa)
    return name, psnr(o, t), false_detail(o, t)


def tune_selfburst(writer):
    """Constrained objective: best mean PSNR among settings whose false detail
    is within max(1.1 × B, B + 0.01) on every tuning scene. Full 512² scenes,
    seeds 0-1, noise None/4000/400; adversarial scenes are not used."""
    from multiprocessing import Pool
    from moire.scenes import TUNE_SCENES
    from params import admissible
    base = [(n, s, iso) for n in TUNE_SCENES for s in (0, 1) for iso in (None, 4000, 400)]

    def per_scene(res):
        fd = {}
        for n, _, f in res:
            fd.setdefault(n, []).append(f)
        return {n: float(np.mean(v)) for n, v in fd.items()}

    with Pool(10) as pool:
        fd_b = per_scene(pool.map(_s_case, [(*c, None) for c in base]))
        print("B false detail per scene:", {k: round(v, 4) for k, v in fd_b.items()}, flush=True)
        grid = {"MATCH_SCALE": [1.5, 3.0, 6.0], "COVER_HALF": [0.1, 0.2, 0.4]}
        for vals in itertools.product(*grid.values()):
            settings = dict(zip(grid, vals))
            t0 = time.time()
            res = pool.map(_s_case, [(*c, settings) for c in base])
            fd = per_scene(res)
            p = float(np.mean([r[1] for r in res]))
            ok = admissible(fd, fd_b)
            worst = max(fd[n] / max(1.1 * fd_b[n], fd_b[n] + 0.01) for n in fd_b)
            row = [
                "S_selfburst", repr(settings), round(p, 3), round(float(np.mean([r[2] for r in res])), 4),
                round(time.time() - t0, 1), int(ok), round(worst, 3)]
            writer.writerow(row)
            print(row, {n: round(v, 4) for n, v in fd.items()}, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["D", "B", "C"]
    from params import apply_tuned
    apply_tuned()
    cs = list(cases((0, 1), (None, 400)))
    with open(OUT / "tuning.csv", "a", newline="") as f:
        w = csv.writer(f)
        if "D" in which:
            sweep("D_dehum", dehum, {"Q_L": [0.01, 0.05, 0.5], "Q_K": [1e-5, 1e-4, 1e-3, 1e-2],
                                     "JUMP_TAU": [25.0, 64.0, 1e9], "FALLBACK_VAR": [1e-3, 4e-3, 4e-2, 1e9]},
                  dehum.dehum_method, cs, w)
        if "B" in which:
            sweep("B_diffusion", diffusion, {"ITERS": [20, 50, 120], "KAPPA_MULT": [1.0, 2.0, 4.0],
                                             "OUTER": [1, 3]},
                  diffusion.diffusion_method, cs, w)
        if "D2" in which:  # extension: Q_K hit the top of the first grid
            sweep("D_dehum", dehum, {"Q_L": [0.01, 0.05], "Q_K": [1e-4, 1e-3, 1e-2],
                                     "JUMP_TAU": [25.0, 64.0], "FALLBACK_VAR": [4e-3, 1e9]},
                  dehum.dehum_method, cs, w)
        if "B2" in which:  # extension: ITERS and KAPPA_MULT hit the bottom
            sweep("B_diffusion", diffusion, {"ITERS": [5, 10, 20], "KAPPA_MULT": [0.25, 0.5, 1.0],
                                             "OUTER": [1]},
                  diffusion.diffusion_method, cs, w)
        if "H" in which:
            sweep("H_hybrid", hybrid, {"EDGE_TAU": [0.04, 0.08, 0.16], "DISAGREE_TAU": [0.1, 0.2, 0.4, float("inf")]},
                  hybrid.hybrid_method, cs, w)
        if "H2" in which:  # extension: DISAGREE_TAU hit the bottom of the grid
            sweep("H_hybrid", hybrid, {"EDGE_TAU": [0.02, 0.04], "DISAGREE_TAU": [0.0125, 0.025, 0.05, 0.1]},
                  hybrid.hybrid_method, cs, w)
        if "HE" in which:
            sweep("H_edge_only", hybrid, {"EDGE_ONLY_TAU": [0.01, 0.02, 0.04, 0.08],
                                                   "EDGE_ONLY_DILATE": [9, 17, 25, 33]},
                  hybrid.edge_only_method, cs, w)
        if "S" in which:
            tune_selfburst(w)
        if "C" in which:
            # Same crops, seeds and iteration count as the benchmark uses.
            sweep("C_variational", variational, {"LAM_TV": [1e-4, 1e-3, 1e-2], "MU_C": [1e-4, 1e-3, 1e-2]},
                  "C300", cs, w)


if __name__ == "__main__":
    main()
