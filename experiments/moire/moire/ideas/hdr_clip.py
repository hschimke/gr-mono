"""Idea 9a: CFA-as-HDR-Bracket — recover partially clipped highlights from
unclipped companion channels instead of falling back to blocky 2x2 merge4.

Where a 2x2 block has NO clipped sites, this matches tuned B (rust_pixel_edge)
identically. Where a block is partially clipped (at least one unclipped site),
chromaticity ratios (c1, c2) are diffused inward from the unclipped halo and
the unclipped companion site(s) supply full-resolution luminance headroom.
Fully clipped blocks (all sites clipped) output flat white."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from ..baselines import merge4_up
from ..carrier import RATIO_TRUST, axis_carriers, from_products, lowpass, ratios, wb_domain
from ..cfa import Cfa, carriers, m_white
from ..compose import blocks_of, compose, wb_gains
from ..diffusion import BINOMIAL3, conductance, diffuse, seed_ratios
from . import Idea, register

# Match Rust pixel-edge (edge.rs) tuned settings without mutating module globals
B_ITERS = 5
B_KAPPA_MULT = 0.25


def tuned_b_products(cfa: Cfa):
    """Exact tuned B (matching rust_pixel_edge): 1 outer pass, 5 steps, kappa*0.25."""
    u = wb_domain(cfa)
    ok = ~blocks_of(cfa.clipped)
    s1, _ = carriers(cfa.pattern, u.shape)
    h, vv = axis_carriers(cfa.pattern, u.shape)
    raw = [lowpass(a, ok, BINOMIAL3) for a in (u, u * s1, 2 * u * h, 2 * u * vv)]
    c1_s, c2_s = seed_ratios(cfa, "A")
    gy1, gx1 = np.gradient(c1_s)
    gy2, gx2 = np.gradient(c2_s)
    e = gy1 * gy1 + gx1 * gx1 + gy2 * gy2 + gx2 * gx2
    kappa = B_KAPPA_MULT * np.sqrt(np.median(e)) + 1e-6
    g = 1.0 / (1.0 + e / (kappa * kappa))
    cur = diffuse(raw, g, B_ITERS)
    return u, cur


BINOMIAL5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _sep_bin3(a: np.ndarray) -> np.ndarray:
    return convolve(convolve(a, BINOMIAL3[None, :], mode="mirror"), BINOMIAL3[:, None], mode="mirror")


def _sep_bin5(a: np.ndarray) -> np.ndarray:
    return convolve(convolve(a, BINOMIAL5[None, :], mode="mirror"), BINOMIAL5[:, None], mode="mirror")


def _inward_ratios(c1: np.ndarray, c2: np.ndarray, known: np.ndarray,
                   bright_w: np.ndarray, steps: int, neutral_pull: float) -> tuple[np.ndarray, np.ndarray]:
    """Diffuse (c1, c2) from bright unclipped halo pixels into clipped regions,
    weighting pinned pixels by brightness^2 so dim noisy surrounds never bleed
    into bright highlights, and pulling toward neutral (0, 0) far from halos."""
    if not known.any():
        return np.zeros_like(c1), np.zeros_like(c2)
    w0 = np.where(known, np.maximum(bright_w, 0.0) ** 2, 0.0)
    w = w0.copy()
    wc1 = w0 * c1
    wc2 = w0 * c2
    for _ in range(steps):
        w = _sep_bin3(w)
        wc1 = _sep_bin3(wc1)
        wc2 = _sep_bin3(wc2)
        w = np.where(known, w0, w)
        wc1 = np.where(known, w0 * c1, wc1)
        wc2 = np.where(known, w0 * c2, wc2)
    den = w + neutral_pull
    return wc1 / den, wc2 / den


def hdr_clip_method(cfa: Cfa, steps: int = 8, neutral_pull: float = 0.02) -> np.ndarray:
    u, cur = tuned_b_products(cfa)
    big_c1, big_c2, _ = from_products(cfa, u, *cur)
    base_out = compose(cfa, big_c1, big_c2, gains=wb_gains(cfa))
    bad = blocks_of(cfa.clipped)
    if not bad.any():
        return base_out

    c1_b, c2_b, _ = ratios(*cur)
    base_u = cur[0]
    # Only pin pixels whose full 3x3 BINOMIAL3 footprint was unclipped
    known = _sep_bin3((~bad).astype(np.float64)) > 0.999
    c1_in, c2_in = _inward_ratios(c1_b, c2_b, known, base_u, steps, neutral_pull)
    s1, s2 = carriers(cfa.pattern, u.shape)
    f = 1.0 + c1_in * s1 + c2_in * s2

    # Unclipped photosite luminance estimates, weighted by f^2 (strong channels dominate)
    unclip = ~cfa.clipped
    f_safe = np.maximum(f, 0.1)
    w_site = np.where(unclip & (f > 0.1), f_safe * f_safe, 0.0)
    l_site = np.where(w_site > 0.0, u / f_safe, 0.0)

    # Smooth companion luminance from unclipped sites in 3x3 neighbourhood (BINOMIAL3):
    # avoids amplifying single-site weak-channel noise inside clipped blocks while
    # preserving smooth, full-resolution highlight roll-off without 2x2 staircases.
    num = _sep_bin5(w_site * l_site)
    den = _sep_bin5(w_site)
    has_comp = den > 1e-6
    l_comp = np.where(has_comp, num / np.maximum(den, 1e-12), 0.0)
    l_rec = np.where(unclip, l_comp, np.maximum(l_comp, u / np.maximum(f, 0.1)))

    # Convert (l_rec, c1_in, c2_in) to mono in merge4 units
    g = wb_gains(cfa)
    w = cfa.weights / g
    norm = cfa.weights.sum() * m_white(cfa)
    a_c = c1_in * l_rec
    b_c = c2_in * l_rec
    hdr_out = (w[0] * (l_rec + a_c + b_c) + w[1] * (l_rec - a_c) + w[2] * (l_rec + a_c - b_c)) / norm

    # Fully clipped blocks (no unclipped companion in neighbourhood) -> flat white (>= 1.0)
    full_fallback = np.maximum(1.0, merge4_up(cfa))
    rec = np.where(has_comp, hdr_out, full_fallback)
    return np.where(bad, rec, base_out)


def _bar(res: dict) -> tuple[bool, str]:
    ch = res["clipped_highlights"]
    got = ch["psnr_masked:partial_clip"]
    ref = ch["psnr_masked:partial_clip_of"][ch["ref_base"]]
    gain = got - ref
    ok = gain >= 1.5
    return ok, f"clipped_highlights partial_clip {got:.2f} vs {ref:.2f} ({gain:+.2f} dB, need >= +1.5)"


register(Idea(
    "hdr_clip",
    hdr_clip_method,
    home=("clipped_highlights", "red_light"),
    bar=_bar,
    base="rust_pixel_edge",
    extra=("psnr_masked:partial_clip",),
    hdr_clip=True,
))
