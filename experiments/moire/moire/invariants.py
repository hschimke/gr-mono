"""The five safety invariants every method must keep, as a library so the
ladder's T0 can run them on a method that isn't registered yet.

check() returns {name: None on a pass, or the failure message}."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .baselines import merge4_up
from .cfa import Cfa
from .metrics import grid
from .scenes import NEUTRAL, SCENES, mosaic

RGGB = np.array([[0, 1], [1, 2]])
GRBG = np.array([[1, 0], [2, 1]])
W1 = np.ones(3)
RED = np.array([1.0, 0.1, 0.02])


def _tex(n=96):
    return SCENES["texture"](3)[:n, :n]


def clip_rule(method) -> None:
    rgb = _tex()
    rgb[:48] = 1.1 * NEUTRAL  # green sites clip, red and blue don't
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_array_equal(method(cfa)[:48], merge4_up(cfa)[:48])


def dark_noise_finite(method) -> None:
    rng = np.random.default_rng(5)
    cfa, _ = mosaic(np.zeros((64, 64, 3)), RGGB, NEUTRAL, W1, None, 0)
    cfa.v = rng.normal(0, 0.002, cfa.v.shape)
    out = method(cfa)
    assert np.isfinite(out).all(), "non-finite output"
    assert np.abs(out).mean() < 0.01, f"dark mean {np.abs(out).mean():.4f}"


def phase_invariance(method, mirror_tol: float = 1e-6) -> None:
    # Mirroring an even-width RGGB mosaic gives GRBG with the same 2x2 blocks.
    rgb = _tex()
    a, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    b, _ = mosaic(rgb[:, ::-1].copy(), GRBG, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(method(b), method(a)[:, ::-1], atol=mirror_tol)


def red_weights_flat_neutral(method) -> None:
    cfa, _ = mosaic(np.ones((96, 96, 3)) * 0.4 * NEUTRAL, RGGB, NEUTRAL, RED, None, 0)
    g = grid(method(cfa))
    assert g < 0.01, f"grid {g:.4f}"


def flat_colour_borders(method) -> None:
    cfa, truth = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    err = np.abs(method(cfa) - truth).max()
    assert err < 1e-3, f"max error {err:.2e}"


def flat_colour_flat(method) -> None:
    """For ideas that change tone on purpose: a flat colour must still come
    out flat (no grid, no border seams), whatever its level."""
    cfa, _ = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    out = method(cfa)
    spread = (out.max() - out.min()) / max(abs(out.mean()), 1e-12)
    assert spread < 1e-3, f"flat colour spread {spread:.2e}"


GRIDDY_SKIP = ("clip_rule", "red_weights_flat_neutral", "flat_colour_borders")


def check(method: Callable[[Cfa], np.ndarray], griddy: bool = False, mirror_tol: float = 1e-6,
          changes_tone: bool = False) -> dict[str, str | None]:
    """griddy=True skips the three checks pixel mode fails by design;
    changes_tone=True checks a flat colour is flat instead of equal to the
    equal-weight truth."""
    checks = {
        "clip_rule": lambda: clip_rule(method),
        "dark_noise_finite": lambda: dark_noise_finite(method),
        "phase_invariance": lambda: phase_invariance(method, mirror_tol),
        "red_weights_flat_neutral": lambda: red_weights_flat_neutral(method),
        "flat_colour_borders": (lambda: flat_colour_flat(method)) if changes_tone
        else (lambda: flat_colour_borders(method)),
    }
    res: dict[str, str | None] = {}
    for name, fn in checks.items():
        if griddy and name in GRIDDY_SKIP:
            continue
        try:
            fn()
            res[name] = None
        except AssertionError as e:
            res[name] = str(e).strip().splitlines()[0] if str(e).strip() else "assertion failed"
    return res
