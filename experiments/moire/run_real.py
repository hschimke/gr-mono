"""Real GR IV files: pick three crops per sample automatically (a coloured
light, the finest detail, green foliage-like texture), run every method,
and write grid scores plus contact sheets. Expects full-frame dumps in
data/ from `cargo run --release -p grmono --example dump_cfa -- <DNG> data`."""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter, laplace

from params import apply_tuned
from moire.selfburst.method import selfburst_maps
from moire.baselines import _blocks, merge4_block, pixel_local
from moire.cfa import load_dump
from moire.compose import wb_gains
from moire.metrics import grid

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "results"
STEMS = ["R0000486", "R0000508", "R0000523"]
CROP, MARGIN, SHOW, ZOOM = 384, 32, 192, 3
# Chosen by eye from thumbnails (photosite origins); the automatic picker
# chose plain sky and high-ISO noise, so it is only a fallback.
CROPS = {
    "R0000486": {"windows": (1250, 3570), "foliage": (2130, 3010), "antenna": (1200, 5450)},
    "R0000508": {"taillights": (2150, 4300), "plate": (2140, 2980), "streetlamp": (550, 140)},
    "R0000523": {"stripes": (1810, 5330), "leaves": (130, 3410), "face": (1010, 1810)},
}


def pick_crops(cfa):
    """Block-grid scores; returns {name: (y, x)} photosite origins."""
    vb = _blocks(cfa.v)
    pat = cfa.pattern.reshape(4)
    g = wb_gains(cfa)
    ch = np.stack([vb[pat == c].mean(0) * g[c] for c in range(3)])
    m = merge4_block(cfa)
    sat = (ch.max(0) - ch.min(0)) / (ch.max(0) + 1e-3)
    win = CROP // 2
    scores = {
        "light": uniform_filter(sat * np.clip(m, 0, 1) * (m > 0.05), win // 2),
        "detail": uniform_filter(laplace(np.sqrt(np.clip(m, 0, None))) ** 2, win // 2),
        "foliage": uniform_filter(laplace(np.sqrt(np.clip(m, 0, None))) ** 2
                                  * (ch[1] > 1.1 * np.maximum(ch[0], ch[2])), win // 2),
    }
    taken, out = [], {}
    by, bx = m.shape
    for name, s in scores.items():
        s = s.copy()
        b = win // 2 + MARGIN
        s[:b], s[-b:], s[:, :b], s[:, -b:] = -1, -1, -1, -1
        for ty, tx in taken:
            s[max(ty - win, 0):ty + win, max(tx - win, 0):tx + win] = -1
        cy, cx = np.unravel_index(np.argmax(s), s.shape)
        taken.append((cy, cx))
        out[name] = (int(2 * cy - CROP // 2), int(2 * cx - CROP // 2))
    return out


def crop_cfa(cfa, y, x, n):
    y0, x0 = y - MARGIN, x - MARGIN
    sl = (slice(y0, y0 + n + 2 * MARGIN), slice(x0, x0 + n + 2 * MARGIN))
    return replace(cfa, v=cfa.v[sl].copy(), clipped=cfa.clipped[sl].copy())


def to_png(a, expo):
    d = np.clip(a / expo, 0, 1) ** (1 / 2.2)
    img = (d * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(img).resize((a.shape[1] * ZOOM, a.shape[0] * ZOOM), Image.NEAREST)


def map_png(a, vmax):
    img = (np.clip(a / vmax, 0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(img).resize((a.shape[1] * ZOOM, a.shape[0] * ZOOM), Image.NEAREST)


def sheet(tiles, path):
    cols = 4
    w, h = tiles[0][1].size
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("L", (cols * w, rows * (h + 28)), 255)
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    for i, (name, im) in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(im, (c * w, r * (h + 28) + 28))
        d.text((c * w + 6, r * (h + 28) + 2), name, fill=0, font=font)
    canvas.save(path)


def main():
    print("tuned:", apply_tuned())
    from moire.registry import METHODS

    only = set(sys.argv[1:]) or set(METHODS)
    OUT.mkdir(exist_ok=True)
    rows = []
    for stem in STEMS:
        full = load_dump(DATA, stem)
        crops = CROPS.get(stem) or pick_crops(full)
        for cname, (y, x) in crops.items():
            sub = crop_cfa(full, y, x, CROP)
            inner = (slice(MARGIN, MARGIN + CROP), slice(MARGIN, MARGIN + CROP))
            c0 = MARGIN + (CROP - SHOW) // 2
            show = (slice(c0, c0 + SHOW), slice(c0, c0 + SHOW))
            expo = np.percentile(pixel_local(sub)[inner], 99.5)
            tiles = []
            for name, fn in METHODS.items():
                if name not in only:
                    continue
                t0 = time.time()
                maps = selfburst_maps(sub) if name == "S_selfburst" else None
                o = maps["mono"] if maps else fn(sub)
                dt = time.time() - t0
                rows.append([stem, cname, y, x, name, grid(o[inner]), dt])
                im = to_png(o[show], expo)
                tiles.append((name, im))
                if maps:
                    # How much of each site was measured from copies, and by how many.
                    tiles.append(("S coverage (0-1)", map_png(maps["coverage"][show], 1.0)))
                    tiles.append(("S copies (0-8)", map_png(maps["copies"][show], 8.0)))
                print(stem, cname, name, f"grid {rows[-1][5]:.3f}", f"{dt:.1f}s", flush=True)
            if only == set(METHODS):
                sheet(tiles, OUT / f"{stem}_{cname}_sheet.png")
    if only != set(METHODS) and (OUT / "real.csv").exists():
        # Partial run: replace just these methods' rows; sheets stay as they are.
        with open(OUT / "real.csv") as f:
            old = [r for r in list(csv.reader(f))[1:] if r[4] not in only]
        rows = old + rows
    with open(OUT / "real.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "crop", "y", "x", "method", "grid", "seconds"])
        for r in rows:
            w.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in r])


if __name__ == "__main__":
    main()
