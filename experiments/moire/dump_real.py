"""Dump real GR IV data once, for the fast gates and the real-crop panel.

- data/blocks/<stem>_blocks.npy + .json: every GR IV sample, block planes.
- data/crops/<stem>_<name>/: the nine crops of run_real.CROPS at 384².

Existing outputs are skipped, so re-running is cheap."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BIN = ROOT / "target" / "release" / "examples" / "dump_cfa"
SAMPLES = ROOT / "samples"
DATA = HERE / "data"
CROP = 384


def main() -> None:
    from run_real import CROPS

    subprocess.run(["cargo", "build", "--release", "-p", "grmono", "--example", "dump_cfa"],
                   cwd=ROOT, check=True)
    out = DATA / "blocks"
    for dng in sorted(SAMPLES.glob("R*.DNG")):
        if not (out / f"{dng.stem}_blocks.npy").exists():
            subprocess.run([BIN, dng, out, "--blocks"], check=True)
    for stem, crops in CROPS.items():
        for name, (y, x) in crops.items():
            d = DATA / "crops" / f"{stem}_{name}"
            if not (d / f"{stem}_v.npy").exists():
                subprocess.run([BIN, SAMPLES / f"{stem}.DNG", d, f"{y},{x},{CROP},{CROP}"], check=True)


if __name__ == "__main__":
    sys.exit(main())
