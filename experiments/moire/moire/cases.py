"""Test cases by name, and cached baselines on them.

A case is a scene at a seed, noise level and crop size. Synthetic RGB
scenes come from `scenes.SCENES`; spectral ones are registered later by
`spectral.scenes`. Noise seeds follow the existing harness: 100 + seed for
the training seeds (0, 1), 1000 + seed for the reporting seeds."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .cache import cached
from .cfa import Cfa
from .scenes import NEUTRAL, OLD_SCENES, SCENES, mosaic

RGGB = np.array([[0, 1], [1, 2]])
BASELINES = ("bilinear", "B_diffusion", "pixel_local", "rust_pixel_local", "rust_pixel_edge")
RUST = ("rust_pixel_local", "rust_pixel_edge")
SENTINELS = ("zoneplate_colour", "colour_edges", "red_light")


@dataclass
class Case:
    cfa: Cfa
    truth: np.ndarray
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    mono_noisy: np.ndarray | None = None
    clamp: bool = True


def noise_seed(seed: int) -> int:
    return 100 + seed if seed < 2 else 1000 + seed


def _rgb_case(name: str) -> Callable[[int, float | None, int], Case]:
    def make(seed: int, iso: float | None, n: int) -> Case:
        rgb = SCENES[name](seed)
        o = (rgb.shape[0] - n) // 2
        cfa, truth = mosaic(rgb[o:o + n, o:o + n], RGGB, NEUTRAL, np.ones(3), iso, noise_seed(seed))
        return Case(cfa, truth)
    return make


CASES: dict[str, Callable[[int, float | None, int], Case]] = {name: _rgb_case(name) for name in SCENES}
T1_SCENES_ALL: list[str] = list(OLD_SCENES)


def register(name: str, make: Callable[[int, float | None, int], Case], t1: bool = True) -> None:
    CASES[name] = make
    if t1 and name not in T1_SCENES_ALL:
        T1_SCENES_ALL.append(name)


def case(name: str, seed: int, iso: float | None, n: int) -> Case:
    return cached(("case", name, seed, iso, n), lambda: CASES[name](seed, iso, n))


def _python_baseline(method: str, c: Case) -> np.ndarray:
    """Run a registered method with its tuned settings, then put every tuned
    module's settings back, so caching a baseline doesn't change what other
    code in this process sees."""
    from params import MODULES, apply_tuned
    from .registry import METHODS
    saved = [(m, {k: v for k, v in vars(m).items() if k.isupper()}) for m in set(MODULES.values())]
    try:
        apply_tuned()
        return METHODS[method](c.cfa)
    finally:
        for m, attrs in saved:
            for k, v in attrs.items():
                setattr(m, k, v)


def warm(names, seeds, isos, n) -> None:
    """Fill the cache for every baseline on these cases, the Rust modes in one
    batch."""
    from .rust import rust_modes
    keys = [(nm, s, i) for nm in names for s in seeds for i in isos]
    todo = [k for k in keys if not _has(("baseline", "rust_pixel_local", *k, n))]
    if todo:
        outs = rust_modes([case(*k, n).cfa for k in todo])
        for k, o in zip(todo, outs):
            for m in RUST:
                cached(("baseline", m, *k, n), lambda o=o, m=m: o[m])
    for k in keys:
        for m in BASELINES:
            if m not in RUST:
                baseline(m, *k, n)


def _has(key: tuple) -> bool:
    import hashlib
    from . import cache
    k = hashlib.sha1(repr((cache.package_hash(), *key)).encode()).hexdigest()
    return (cache.ROOT / f"{k}.pkl").exists()


def baseline(method: str, name: str, seed: int, iso: float | None, n: int) -> np.ndarray:
    if method in RUST:
        if not _has(("baseline", method, name, seed, iso, n)):
            warm([name], [seed], [iso], n)
        return cached(("baseline", method, name, seed, iso, n), lambda: None)
    return cached(("baseline", method, name, seed, iso, n), lambda: _python_baseline(method, case(name, seed, iso, n)))


def _clipped_highlights_case(seed: int, iso: float | None, n: int) -> Case:
    from .scenes import clipped_highlights
    from .compose import blocks_of
    rgb = clipped_highlights(seed)
    o = (rgb.shape[0] - n) // 2
    sub = rgb[o:o + n, o:o + n]
    cfa, truth = mosaic(sub, RGGB, NEUTRAL, np.ones(3), iso, noise_seed(seed))
    # Partially clipped block mask: at least 1 site clipped, at least 1 RGB channel unclipped
    by, bx = n // 2, n // 2
    blk_clip = cfa.clipped.reshape(by, 2, bx, 2)
    any_clip = blk_clip.any(axis=(1, 3))
    r_c = blk_clip[:, 0, :, 0]
    g_c = blk_clip[:, 0, :, 1] & blk_clip[:, 1, :, 0]
    b_c = blk_clip[:, 1, :, 1]
    all_ch = r_c & g_c & b_c
    part_blk = any_clip & (~all_ch)
    partial_mask = np.repeat(np.repeat(part_blk, 2, axis=0), 2, axis=1)
    return Case(cfa, truth, masks={"partial_clip": partial_mask}, clamp=False)


register("clipped_highlights", _clipped_highlights_case, t1=False)

from .spectral import scenes as _spectral_scenes  # noqa: E402,F401  (registers spectral cases)
