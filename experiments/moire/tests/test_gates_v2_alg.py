from __future__ import annotations

import numpy as np

from moire.gates import hankel, mdl, selfboot, uot
from moire.scenes import NEUTRAL, mosaic


def test_block_hankel_rank_low_on_pure_sine():
    yy, xx = np.mgrid[0:32, 0:32]
    s = 0.5 + 0.3 * np.cos(2 * np.pi * xx / 3.1)
    rgb = np.stack([0.8 * s, 0.5 * s, 0.3 * s], axis=2)
    h = hankel.block_hankel_patches(rgb, stride=4)
    sv = np.linalg.svd(h, compute_uv=False)
    e3 = (sv[:, :3] ** 2).sum(axis=1) / np.maximum((sv ** 2).sum(axis=1), 1e-12)
    assert float(np.median(e3)) > 0.99


def test_tile_lpc_bits_penalizes_bayer_grid_more_than_sine():
    yy, xx = np.mgrid[0:64, 0:64]
    sine = 0.5 + 0.3 * np.cos(2 * np.pi * xx / 3.1)
    grid = sine * np.where((yy + xx) % 2 == 0, 1.3, 0.7)
    b_sine = mdl.tile_lpc_bits(sine, tile=16)
    b_grid = mdl.tile_lpc_bits(grid, tile=16)
    assert b_grid > b_sine + 1.0


def test_sinkhorn_g12_runs_and_stays_in_bounds():
    yy, xx = np.mgrid[0:32, 0:32]
    g1 = np.where(xx >= 16, 0.8, 0.2).astype(float)
    g2 = np.where(xx >= 15, 0.8, 0.2).astype(float)
    bary = uot.sinkhorn_g12(g1, g2, iters=5, eps=0.05, rho=0.5)
    assert bary.shape == g1.shape
    assert np.isfinite(bary).all()
    assert bary.min() >= 0.15 and bary.max() <= 0.85


def test_selfboot_exact_on_flat_colour():
    rgb = np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1])
    cfa, truth = mosaic(rgb, np.array([[0, 1], [1, 2]]), NEUTRAL, np.ones(3), None, 0)
    out = selfboot.fit_and_apply(cfa)
    assert np.abs(out - truth).max() < 1e-2
