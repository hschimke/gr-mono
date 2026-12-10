"""Gate 9b: wavelength-scaled Airy diffraction MTF across real GR IV samples.

Reads FNumber from each sample DNG's EXIF IFD and compares normalised
high-frequency gradient energy of B vs R on near-neutral edges."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..cfa import load_blocks
from . import GateResult, block_files, channel_planes

SAMPLES = Path(__file__).resolve().parents[4] / "samples"
FNUM_MIN = 5.6
SHARE_MIN = 0.20
RATIO_MIN = 1.10


def read_fnumber(path: Path) -> float | None:
    """Minimal seek-based TIFF/EXIF parser for tag 33437 (FNumber)."""
    with path.open("rb") as f:
        hdr = f.read(8)
        if len(hdr) < 8 or hdr[:2] not in (b"II", b"MM"):
            return None
        bo = "<" if hdr[:2] == b"II" else ">"
        ifd0 = struct.unpack_from(bo + "I", hdr, 4)[0]

        def _find_tag(offset: int, want: int):
            if offset <= 0:
                return None
            f.seek(offset)
            raw_n = f.read(2)
            if len(raw_n) < 2:
                return None
            n = struct.unpack(bo + "H", raw_n)[0]
            entries = f.read(12 * n)
            if len(entries) < 12 * n:
                return None
            for i in range(n):
                tag, typ, cnt, val = struct.unpack_from(bo + "HHII", entries, 12 * i)
                if tag == want:
                    return typ, cnt, val
            return None

        exif = _find_tag(ifd0, 34665)
        if exif is None:
            return None
        fn = _find_tag(exif[2], 33437)
        if fn is None or fn[0] != 5:
            return None
        f.seek(fn[2])
        rat = f.read(8)
        if len(rat) < 8:
            return None
        num, den = struct.unpack(bo + "II", rat)
        return (num / den) if den else None


def neutral_br_sharpness(r: np.ndarray, g: np.ndarray, b: np.ndarray,
                         neutral=(1.0, 1.0, 1.0)) -> float:
    """Median RMS(|grad B|) / RMS(|grad R|) on bright near-neutral edges."""
    n = np.asarray(neutral, float)
    rn = r / max(n[0], 1e-6)
    gn = g / max(n[1], 1e-6)
    bn = b / max(n[2], 1e-6)
    rm, gm, bm = (gaussian_filter(x, 2.0) for x in (rn, gn, bn))
    bright = (gm > 0.05) & (gm < 0.85) & (rm > 0.03) & (bm > 0.03)
    neut = (np.abs(np.log(np.maximum(rm, 1e-6) / np.maximum(gm, 1e-6))) < 0.15) & \
           (np.abs(np.log(np.maximum(bm, 1e-6) / np.maximum(gm, 1e-6))) < 0.15)
    gy_g, gx_g = np.gradient(gn)
    eg = np.hypot(gy_g, gx_g) / np.maximum(gm, 1e-4)
    cand = bright & neut
    if cand.sum() < 50:
        return float("nan")
    edge = cand & (eg >= np.percentile(eg[cand], 90))
    if edge.sum() < 20:
        return float("nan")
    gr = np.hypot(*np.gradient(rn))[edge] / np.maximum(rm[edge], 1e-4)
    gb = np.hypot(*np.gradient(bn))[edge] / np.maximum(bm[edge], 1e-4)
    rms_r = float(np.sqrt(np.mean(gr * gr)))
    rms_b = float(np.sqrt(np.mean(gb * gb)))
    return rms_b / max(rms_r, 1e-12)


def gate() -> GateResult:
    files = block_files()
    fnums = {}
    stopped_ratios = []
    wide_ratios = []
    for f in files:
        stem = f.stem.removesuffix("_blocks")
        dng = SAMPLES / f"{stem}.DNG"
        fn = read_fnumber(dng) if dng.exists() else None
        if fn is None:
            continue
        fnums[stem] = fn
        planes, clipped, meta = load_blocks(f)
        r, g, b = channel_planes(planes, meta["pattern"])
        ratio = neutral_br_sharpness(r, g, b, meta["neutral"])
        if not np.isfinite(ratio):
            continue
        if fn >= FNUM_MIN:
            stopped_ratios.append(ratio)
        elif fn <= 3.5:
            wide_ratios.append(ratio)
    share = len(stopped_ratios) / max(len(fnums), 1)
    med_stopped = float(np.median(stopped_ratios)) if stopped_ratios else 0.0
    med_wide = float(np.median(wide_ratios)) if wide_ratios else float("nan")
    alive = share >= SHARE_MIN and med_stopped >= RATIO_MIN
    return GateResult(
        idea="9b_diffraction",
        alive=alive,
        value=med_stopped,
        threshold=RATIO_MIN,
        detail={"n_exif": len(fnums), "n_stopped": len(stopped_ratios),
                "share_stopped": round(share, 4), "med_stopped": round(med_stopped, 4),
                "med_wide": round(med_wide, 4) if np.isfinite(med_wide) else None,
                "fnumbers": fnums},
    )
