"""Idea 11: paint by numbers. A frame's colours come from a few dozen
materials (gate 11: 64 cover 95% of blocks). Fit that palette once, label
each photosite with its material, and give every site the gain of its own
material, so a colour edge is placed between photosites, not smeared over
pixel-local's blur.

- palette: k-means on smoothed block log-chroma (log R/G, log B/G);
- coarse labels per block, refined per site by ICM where a block's 3x3
  neighbourhood holds more than one label;
- gains: pixel-local run per label (same-label blocks only), so a gain never
  averages across an edge; boundary sites blend their two best labels."""
from __future__ import annotations

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter

from ..baselines import _blocks, _shares, _unblock, gauss_blur
from ..cfa import Cfa
from ..compose import apply_clip_rule
from ..noise import site_variance
from . import Idea, register

FLOOR = 0.02        # G level below which a block's chroma isn't trusted
TEX = 0.1           # relative texture allowed in the level model
TRUST = 0.05        # same-label weight at which the per-label gain is trusted half
SWEEPS = 3
PURE = 0.03         # a block is pure when its chroma is within this of all 8 neighbours'
MISFIT = 9.0        # a site whose best label costs more (3 sigma) keeps pixel-local's gain


def _rgb_blocks(cfa: Cfa, sigma: float = 1.0) -> np.ndarray:
    """(3, by, bx) block R, G, B, smoothed over `sigma` blocks."""
    vb = _blocks(cfa.v)
    pat = np.asarray(cfa.pattern).reshape(4)
    return np.stack([gaussian_filter(vb[pat == c].mean(0), sigma, mode="nearest") for c in range(3)])


def _chroma(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (np.maximum(x, 1e-6) for x in rgb)
    return np.stack([np.log(r / g), np.log(b / g)], -1)


def _ok_blocks(cfa: Cfa, rgb: np.ndarray) -> np.ndarray:
    return ~_blocks(cfa.clipped).any(axis=0) & (rgb[1] > FLOOR) & (rgb[0] > 0) & (rgb[2] > 0)


def fit_palette(cfa: Cfa, k: int) -> np.ndarray:
    """(K, 2) log-chroma centres from pure, unclipped blocks with G > 0.02
    (pure: chroma within PURE of all 8 neighbours', so edges add no blend
    colours; if under a tenth of blocks are pure, the purest tenth): a 10%
    subsample (at least 2000 blocks), k-means++ with seed 0."""
    rgb = _rgb_blocks(cfa)
    ch = _chroma(rgb)
    ok = _ok_blocks(cfa, rgb)
    spread = np.max([np.abs(ch - np.stack([_shift(ch[..., i], dy, dx) for i in (0, 1)], -1)).max(-1)
                     for dy, dx in NB], 0)
    pure = ok & (spread <= PURE)
    if ok.any() and pure.sum() < 0.1 * ok.sum():
        pure = ok & (spread <= np.quantile(spread[ok], 0.1))
    pts = ch[pure]
    if len(pts) == 0:
        return np.zeros((1, 2))
    # Order-free: sort, then take evenly spaced points, so a mirrored frame
    # gets the same subsample and the same k-means++ start.
    pts = pts[np.lexsort(pts.T[::-1])]
    n = min(len(pts), max(2000, len(pts) // 10))
    sel = pts[np.linspace(0, len(pts) - 1, n).astype(int)]
    uniq = np.unique(np.round(sel, 4), axis=0)
    if len(uniq) <= k:
        return uniq
    centres, _ = kmeans2(sel, k, minit="++", seed=0)
    return centres


def coarse_labels(cfa: Cfa, pal: np.ndarray) -> np.ndarray:
    """(by, bx) nearest palette entry to each block's smoothed chroma."""
    ch = _chroma(_rgb_blocks(cfa))
    d = ((ch[..., None, :] - pal[None, None]) ** 2).sum(-1)
    return d.argmin(-1)


def _rel(cfa: Cfa, pal: np.ndarray) -> np.ndarray:
    """(K, 4) each label's value per 2x2 position relative to its G."""
    pat = np.asarray(cfa.pattern).reshape(4)
    u = np.stack([np.exp(pal[:, 0]), np.ones(len(pal)), np.exp(pal[:, 1])], 1)
    return u[:, pat]


def _pal_gain(cfa: Cfa, rel: np.ndarray) -> np.ndarray:
    """(K, 4) merge-4-units gain per position for a flat patch of each label."""
    sh = _shares(cfa).reshape(4)
    return (rel @ sh)[:, None] / rel


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    return p[1 + dy:1 + dy + a.shape[0], 1 + dx:1 + dx + a.shape[1]]


NB = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def _candidates(coarse: np.ndarray) -> np.ndarray:
    """(3, by, bx) up to three labels from the 3x3 neighbourhood: own first,
    then the two most frequent others, ties to the smaller label (order-free,
    so mirroring the frame mirrors the result); -1 where there are fewer."""
    nb = np.stack([_shift(coarse, dy, dx) for dy, dx in NB])          # (9, by, bx)
    count = (nb[:, None] == nb[None]).sum(1)                           # (9, by, bx)
    big = int(coarse.max()) + 2
    c0 = coarse
    out = [c0]
    taken = [c0]
    for _ in range(2):
        free = np.all([nb != t for t in taken], 0)
        score = np.where(free, count * big - nb, -1)
        best = np.take_along_axis(nb, score.argmax(0)[None], 0)[0]
        best = np.where(score.max(0) >= 0, best, -1)
        out.append(best)
        taken.append(best)
    return np.stack(out)


def _site(a: np.ndarray, shape) -> np.ndarray:
    """(..., by, bx) -> (..., H, W) by repetition."""
    h, w = shape
    by, bx = a.shape[-2:]
    yy = np.minimum(np.arange(h) // 2, by - 1)
    xx = np.minimum(np.arange(w) // 2, bx - 1)
    return a[..., yy, :][..., xx]


def _costs(cfa: Cfa, pal: np.ndarray, coarse: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """(3, H, W) data cost of each candidate label per site; inf for none.
    Under label l a site is predicted from its four nearest neighbours,
    assumed to be l too: L = mean(v_n / rel_l[pos_n]), pred = L * rel_l[pos].
    A green site's neighbours are R and B, so this judges its label by
    colour, not by a level that texture moves."""
    rel = _rel(cfa, pal)
    h, w = cfa.v.shape
    pos = (np.arange(h)[:, None] % 2) * 2 + np.arange(w)[None, :] % 2
    vp = np.pad(cfa.v, 1, mode="reflect")          # reflect keeps the Bayer phase
    pp = np.pad(pos, 1, mode="reflect")
    nbr = [(vp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w], pp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
           for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    var = site_variance(cfa, cfa.noise)
    out = np.full((3, h, w), np.inf)
    for i in range(3):
        lab = _site(cand[i], (h, w))
        l0 = np.maximum(lab, 0)
        L = sum(v / rel[l0, q] for v, q in nbr) / 4
        pred = L * rel[l0, pos]
        s2 = var + (TEX * np.maximum(pred, FLOOR)) ** 2
        out[i] = np.where(lab >= 0, (cfa.v - pred) ** 2 / s2, np.inf)
    return out


def _icm(cand_site: np.ndarray, cost: np.ndarray, potts: float, active: np.ndarray) -> np.ndarray:
    """Index (0..2) into the candidates per site, by synchronous ICM (every
    site updates at once, so the result doesn't depend on a scan or a
    checkerboard phase that mirroring would flip)."""
    h, w = active.shape
    idx = np.argmin(cost, 0)
    lab = np.take_along_axis(cand_site, idx[None], 0)[0]
    for _ in range(SWEEPS):
        nbs = [np.pad(lab, 1, mode="edge")[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
               for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
        tot = np.stack([cost[i] + potts * sum((n != cand_site[i]) for n in nbs) for i in range(3)])
        idx = np.where(active, np.argmin(tot, 0), idx)
        lab = np.take_along_axis(cand_site, idx[None], 0)[0]
    return idx


def _refine(cfa: Cfa, pal: np.ndarray, coarse: np.ndarray, potts: float):
    cand = _candidates(coarse)
    mixed = (cand[1] >= 0) & ~_blocks(cfa.clipped).any(axis=0)
    shape = cfa.v.shape
    cand_site = _site(cand, shape)
    cost = _costs(cfa, pal, coarse, cand)
    idx = _icm(cand_site, cost, potts, _site(mixed, shape))
    lab = np.take_along_axis(cand_site, idx[None], 0)[0]
    return lab, cand_site, cost, _site(mixed, shape)


def refine_labels(cfa: Cfa, pal: np.ndarray, coarse: np.ndarray, potts: float) -> np.ndarray:
    """(H, W) label per site."""
    return _refine(cfa, pal, coarse, potts)[0]


def _label_gains(cfa: Cfa, pal: np.ndarray, block_lab: np.ndarray, labels, sigma: float) -> dict:
    """label -> (4, by, bx) gain per position: pixel-local over blocks wholly
    of that label, falling back to the label's flat-patch gain."""
    vb = _blocks(cfa.v)
    sh = _shares(cfa).reshape(4)
    m = np.tensordot(sh, vb, 1)
    clip = _blocks(cfa.clipped).any(axis=0)
    pg = _pal_gain(cfa, _rel(cfa, pal))
    out = {}
    for l in labels:
        msk = ((block_lab == l) & ~clip).astype(float)
        wsum = gauss_blur(msk, sigma)
        num = gauss_blur(m * msk, sigma)
        g = np.empty_like(vb)
        for p in range(4):
            d = gauss_blur(vb[p] * msk, sigma)
            k = np.where(d > 0, np.maximum(num, 0) / np.where(d > 0, d, 1), pg[l, p])
            # A correction, not a new gain: within 2x of the material's own.
            k = np.clip(k, pg[l, p] / 2, pg[l, p] * 2)
            t = wsum / (wsum + TRUST)
            g[p] = t * k + (1 - t) * pg[l, p]
        out[l] = g
    return out


def palette_method(cfa: Cfa, k: int = 64, potts: float = 1.0, grad_sigma: float = 2.0) -> np.ndarray:
    pal = fit_palette(cfa, k)
    coarse = coarse_labels(cfa, pal)
    lab, cand_site, cost, active = _refine(cfa, pal, coarse, potts)
    h, w = cfa.v.shape
    # A block's label for the per-label gains: only blocks whose four sites agree.
    lb = _blocks(lab)
    whole = (lb == lb[0]).all(0)
    block_lab = np.where(whole, lb[0], -1)
    present = np.unique(lab)
    gains = _label_gains(cfa, pal, block_lab, present, grad_sigma)
    pos = (np.arange(h)[:, None] % 2) * 2 + np.arange(w)[None, :] % 2
    by, bx = h // 2, w // 2
    yy = np.minimum(np.arange(h) // 2, by - 1)[:, None]
    xx = np.minimum(np.arange(w) // 2, bx - 1)[None, :]

    def gain_of(labels):
        g = np.zeros((h, w))
        for l in np.unique(labels):
            sel = labels == l
            g[sel] = gains[l][pos, yy, xx][sel] if l in gains else 0
        return g

    g = gain_of(lab)
    # A site no material explains keeps pixel-local's gain.
    from ..baselines import pixel_local_gains
    misfit = np.min(cost, 0) > MISFIT
    # Boundary sites: blend the two cheapest candidates by a softmax of cost.
    order = np.argsort(cost, 0)
    c1 = np.take_along_axis(cost, order[:1], 0)[0]
    c2 = np.take_along_axis(cost, order[1:2], 0)[0]
    l2 = np.take_along_axis(cand_site, order[1:2], 0)[0]
    blend = active & np.isfinite(c2) & (l2 != lab) & np.isin(l2, present)
    if blend.any():
        g2 = gain_of(np.where(blend, l2, lab))
        w2 = np.where(blend, 1 / (1 + np.exp(np.clip(0.5 * (c2 - c1), -50, 50))), 0)
        g = (1 - w2) * g + w2 * g2
    if misfit.any():
        g = np.where(misfit, pixel_local_gains(cfa), g)
    return apply_clip_rule(cfa, g * cfa.v)


def _bar(res: dict) -> tuple[bool, str]:
    ce, tc = res["colour_edges"], res["text_on_colour"]
    zp, nd = res["zoneplate_colour"], res["neutral_detail"]
    ok = (ce["psnr"] >= ce["psnr_of"]["B_diffusion"] + 0.5 and tc["psnr"] >= tc["psnr_of"]["B_diffusion"] + 0.5
          and zp["psnr"] >= zp["psnr_of"]["rust_pixel_local"] and nd["psnr"] >= nd["psnr_of"]["rust_pixel_local"])
    return ok, (f"edges {ce['psnr']:.2f} (B {ce['psnr_of']['B_diffusion']:.2f}), "
                f"text {tc['psnr']:.2f} (B {tc['psnr_of']['B_diffusion']:.2f}), "
                f"zone {zp['psnr']:.2f} (rpl {zp['psnr_of']['rust_pixel_local']:.2f}), "
                f"neutral {nd['psnr']:.2f} (rpl {nd['psnr_of']['rust_pixel_local']:.2f})")


register(Idea("palette", palette_method,
              home=("colour_edges", "text_on_colour", "materials", "zoneplate_colour", "neutral_detail"), bar=_bar))
