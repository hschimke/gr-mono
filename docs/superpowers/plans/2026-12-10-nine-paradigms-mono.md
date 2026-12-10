# Nine New Paradigms (Round 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task (or Native execution if chosen by the user). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run 10 cheap premise gates (≤ 60 s each) for the nine new colour-raw-to-monochrome paradigms on branch `new-paradigms-v2`, pause to review the gate table, then climb `T0 → T1 → T2` only for surviving paradigms using the existing cached evaluation harness.

**Architecture:** All new gates live in focused modules under `experiments/moire/moire/gates/` and register in `experiments/moire/gates.py` alongside the Dec 10 gates. Conditional harness hooks (`Case.clamp`, `Idea.hdr_clip`, `clipped_highlights`, `diffraction_f8`) are built only if `9a_hdr_clip` or `9b_diffraction` survive their gates. Surviving paradigms each live in an isolated module under `experiments/moire/moire/ideas/` and climb `experiments/moire/ladder.py` (`t0`, `tune`, `t2`) in fast-to-heavy order before appending results to `experiments/moire/REPORT.md`.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Phase 1: Premise Gates (<= 60s each)"
        D["Real DNGs (samples/) & Block Dumps (data/blocks/)"] --> G1["gates/hdr_clip.py & gates/diffraction.py"]
        S["Cached Synthetic Cases (moire/cases.py)"] --> G2["gates/photon.py, kspace.py, fisherrao.py, isophote.py"]
        S --> G3["gates/selfboot.py, hankel.py, mdl.py, uot.py"]
        G1 --> GR["gates.py -> results/gates.csv"]
        G2 --> GR
        G3 --> GR
    end

    GR --> CP{"Gate Checkpoint\n(kill dead premises)"}

    subgraph "Phase 2: Conditional Hooks (only if 9a or 9b alive)"
        CP -->|9a alive| H1["invariants.py (hdr_clip) + cases.py (Case.clamp) + clipped_highlights"]
        CP -->|9b alive| H2["cfa.py (f_number) + diffraction_f8"]
    end

    subgraph "Phase 3: Survivor Ladder (moire/ideas/)"
        CP -->|survivors| IM["ideas/*.py (<= 1.0s / 256^2)"]
        H1 --> IM
        H2 --> IM
        IM --> LAD["ladder.py: T0 (10s) -> tune T1 (60s, <=12 runs) -> T2 (300s)"]
        LAD --> CSV["results/ladder.csv"]
    end

    subgraph "Phase 4: Verdicts & Report"
        GR --> V["verdicts.py"]
        CSV --> V
        V --> REP["REPORT.md + pair sheets (promoted only)"]
    end
```

**Tech Stack:** Python 3.12 via `uv` in `experiments/moire/`, NumPy, SciPy, Pillow, pytest; existing Rust `cfa_npy` baseline bridge (`moire/rust.py`).

## Global Constraints

- **Branch:** `new-paradigms-v2` (branched from `claude/new-paradigms`; do not modify `claude/new-paradigms`).
- **Working directory for Python/tests:** `/Users/henry/sandbox/gr-mc/experiments/moire` (`uv run pytest`, `uv run python ...`).
- **Dependencies:** Pure NumPy / SciPy / Python stdlib only — no external ML frameworks, no downloaded weights or datasets.
- **Hard budgets:** Gate ≤ 60 s target (120 s timeout); `T0` ≤ 10 s and **≤ 1.0 s per 256²** single-threaded Python; `T1` ≤ 60 s; `T2` ≤ 300 s.
- **Tuning discipline:** ≤ 2 tunable parameters, ≤ 12 evaluations via `ladder.py tune`, at most **1 revision** after a `T1` miss (second miss parks the idea).
- **Admissibility:** Sentinels (`zoneplate_colour`, `colour_edges`, `red_light`) ≥ `−0.1 dB` vs reference base (`rust_pixel_edge` default); false detail ≤ `max(1.1 * fd_ref, fd_ref + 0.01)`.
- **Pragmatic gain-only rule:** Gain-only where a site's channel is trustworthy; neighbour-assisted completion allowed on weak/dark channels and partially clipped highlights (same level as `pixel-edge`).

---

## Phase 1: The Ten Premise Gates

### Task 1: Real-Data Gates (`9a_hdr_clip` and `9b_diffraction`)

**Files:**
- Create: [experiments/moire/moire/gates/hdr_clip.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/hdr_clip.py)
- Create: [experiments/moire/moire/gates/diffraction.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/diffraction.py)
- Modify: [experiments/moire/gates.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/gates.py#L22-L32)
- Test: [experiments/moire/tests/test_gates_v2_real.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_gates_v2_real.py)

**Interfaces:**
- Consumes: `moire.gates.GateResult`, `moire.gates.block_files()`, `moire.gates.channel_planes()`, `moire.cfa.load_blocks()`, `samples/*.DNG`.
- Produces: `hdr_clip.gate() -> GateResult`, `diffraction.read_fnumber(path: Path) -> float | None`, `diffraction.gate() -> GateResult`, registered as `"hdr_clip"` and `"diffraction"` in `gates.py`.

- [ ] **Step 1: Write failing tests for `hdr_clip` and `diffraction` gates**

Create `experiments/moire/tests/test_gates_v2_real.py`:

```python
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from moire.gates import diffraction, hdr_clip


def test_partial_clip_stats_counts_partial_vs_full():
    # 4 blocks: 1 unclipped, 1 G-only clipped (partial), 1 R+G clipped (partial), 1 all clipped (full)
    planes = np.zeros((4, 1, 4), dtype=np.float32)
    planes[:, 0, 0] = [0.2, 0.3, 0.3, 0.2]
    planes[:, 0, 1] = [0.5, 1.0, 1.0, 0.6]  # R and B unclipped -> partial
    planes[:, 0, 2] = [1.0, 1.0, 1.0, 0.4]  # B unclipped -> partial
    planes[:, 0, 3] = [1.0, 1.0, 1.0, 1.0]  # all clipped -> full
    clipped = np.array([[False, True, True, True]])
    pattern = np.array([[0, 1], [1, 2]])
    partial, total = hdr_clip.partial_clip_counts(planes, clipped, pattern)
    assert total == 3
    assert partial == 2


def _write_min_tiff_fnumber(path: Path, num: int, den: int) -> None:
    # Little-endian TIFF: IFD0 at 8 with ExifIFD(34665) -> 26; ExifIFD with FNumber(33437) -> rational at 44
    buf = bytearray()
    buf += b"II" + struct.pack("<HI", 42, 8)
    # IFD0 (1 entry, 2 + 12 + 4 = 18 bytes -> ends at 26)
    buf += struct.pack("<H", 1)
    buf += struct.pack("<HHII", 34665, 4, 1, 26)
    buf += struct.pack("<I", 0)
    # ExifIFD at 26 (1 entry -> ends at 44)
    buf += struct.pack("<H", 1)
    buf += struct.pack("<HHII", 33437, 5, 1, 44)
    buf += struct.pack("<I", 0)
    # Rational at 44
    buf += struct.pack("<II", num, den)
    path.write_bytes(bytes(buf))


def test_read_fnumber_parses_exif_rational(tmp_path: Path):
    p = tmp_path / "test.dng"
    _write_min_tiff_fnumber(p, 80, 10)
    assert diffraction.read_fnumber(p) == pytest.approx(8.0)


def test_neutral_br_sharpness_ratio_detects_blurrier_red():
    from scipy.ndimage import gaussian_filter

    yy, xx = np.mgrid[0:64, 0:64]
    base = 0.2 + 0.6 * (xx >= 32).astype(np.float64)
    r = gaussian_filter(base, 1.5)
    g = gaussian_filter(base, 1.0)
    b = gaussian_filter(base, 0.5)
    ratio = diffraction.neutral_br_sharpness(r, g, b)
    assert ratio > 1.25
```

- [ ] **Step 2: Run test to verify it fails**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_real.py -v`
Expected: FAIL with `ImportError: cannot import name 'diffraction' from 'moire.gates'`.

- [ ] **Step 3: Implement `hdr_clip.py` and `diffraction.py`, and wire into `gates.py`**

Create `experiments/moire/moire/gates/hdr_clip.py`:

```python
"""Gate 9a: how many clipped 2x2 blocks on real GR IV frames still have at
least one unclipped colour channel?"""
from __future__ import annotations

import numpy as np

from ..cfa import load_blocks
from . import GateResult, block_files

THRESHOLD = 0.25
CLIP_LEVEL = 0.999
MIN_CLIPPED_BLOCKS = 10


def partial_clip_counts(planes: np.ndarray, clipped: np.ndarray, pattern) -> tuple[int, int]:
    """Return (partially_clipped_blocks, total_clipped_blocks). A clipped block
    is partial if at least one of the 3 RGB channels has an unclipped site."""
    total = int(clipped.sum())
    if total == 0:
        return 0, 0
    p = np.asarray(pattern).reshape(4)
    is_clip = planes >= CLIP_LEVEL
    ch_all_clip = np.stack([is_clip[p == c].all(axis=0) for c in (0, 1, 2)], axis=0)
    has_unclipped_ch = (~ch_all_clip).any(axis=0)
    partial = int((clipped & has_unclipped_ch).sum())
    return partial, total


def gate() -> GateResult:
    files = block_files()
    shares = []
    per_frame = {}
    for f in files:
        planes, clipped, meta = load_blocks(f)
        partial, total = partial_clip_counts(planes, clipped, meta["pattern"])
        if total >= MIN_CLIPPED_BLOCKS:
            share = partial / total
            shares.append(share)
            per_frame[f.stem.removesuffix("_blocks")] = {
                "partial": partial, "total": total, "share": round(share, 4),
            }
    med = float(np.median(shares)) if shares else 0.0
    return GateResult(
        idea="9a_hdr_clip",
        alive=med >= THRESHOLD,
        value=med,
        threshold=THRESHOLD,
        detail={"frames_with_clip": len(shares), "total_frames": len(files),
                "min_share": float(min(shares)) if shares else 0.0,
                "max_share": float(max(shares)) if shares else 0.0,
                "per_frame": per_frame},
    )
```

Create `experiments/moire/moire/gates/diffraction.py`:

```python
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
    """Minimal pure-Python TIFF/EXIF parser for tag 33437 (FNumber)."""
    data = path.read_bytes()
    if len(data) < 8 or data[:2] not in (b"II", b"MM"):
        return None
    bo = "<" if data[:2] == b"II" else ">"
    ifd0 = struct.unpack_from(bo + "I", data, 4)[0]

    def _find_tag(offset: int, want: int):
        if offset <= 0 or offset + 2 > len(data):
            return None
        n = struct.unpack_from(bo + "H", data, offset)[0]
        for i in range(n):
            pos = offset + 2 + 12 * i
            if pos + 12 > len(data):
                break
            tag, typ, cnt, val = struct.unpack_from(bo + "HHII", data, pos)
            if tag == want:
                return typ, cnt, val
        return None

    exif = _find_tag(ifd0, 34665)
    if exif is None:
        return None
    fn = _find_tag(exif[2], 33437)
    if fn is None or fn[0] != 5 or fn[2] + 8 > len(data):
        return None
    num, den = struct.unpack_from(bo + "II", data, fn[2])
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
```

Modify `experiments/moire/gates.py` to register `hdr_clip` and `diffraction` in `_gates()`:

```diff
 def _gates():
-    from moire.gates import ca, glow, noise, palette
-    g = {"ca": [ca.gate], "glow": [glow.gate], "noise": [noise.gate], "palette": [palette.gate]}
+    from moire.gates import ca, diffraction, glow, hdr_clip, noise, palette
+    g = {
+        "ca": [ca.gate], "glow": [glow.gate], "noise": [noise.gate], "palette": [palette.gate],
+        "hdr_clip": [hdr_clip.gate], "diffraction": [diffraction.gate],
+    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_real.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/gates/hdr_clip.py experiments/moire/moire/gates/diffraction.py experiments/moire/gates.py experiments/moire/tests/test_gates_v2_real.py
git commit -m "feat(moire): add 9a_hdr_clip and 9b_diffraction premise gates"
```

---

### Task 2: Physics & Geometry Gates (`1_photon`, `2_kspace`, `4_fisherrao`, `6_isophote`)

**Files:**
- Create: [experiments/moire/moire/gates/photon.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/photon.py)
- Create: [experiments/moire/moire/gates/kspace.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/kspace.py)
- Create: [experiments/moire/moire/gates/fisherrao.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/fisherrao.py)
- Create: [experiments/moire/moire/gates/isophote.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/isophote.py)
- Modify: [experiments/moire/gates.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/gates.py#L22-L36)
- Test: [experiments/moire/tests/test_gates_v2_phys.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_gates_v2_phys.py)

**Interfaces:**
- Consumes: `moire.cases.case`, `moire.cfa.colour_map`, `moire.cfa.carriers`, `moire.carrier.wb_domain`, `moire.diffusion.diffusion_method`, `moire.metrics.psnr`.
- Produces: `photon.gate()`, `kspace.gate()`, `fisherrao.gate()`, `isophote.gate()`, plus reusable helpers `photon.gamma_poisson_estimate(...)`, `kspace.green_quincunx_orientation(...)`, `fisherrao.spherical_diffuse(...)`, `isophote.jacobian_s2_ratio(...)`.

- [ ] **Step 1: Write failing unit tests for the 4 physics/geometry gates**

Create `experiments/moire/tests/test_gates_v2_phys.py`:

```python
from __future__ import annotations

import numpy as np

from moire.gates import fisherrao, isophote, kspace, photon


def test_gamma_poisson_limits():
    # High SNR / strong p_c -> approaches N_obs / p_c
    n_obs = np.array([1000.0])
    p_c = np.array([0.5])
    mu = np.array([1800.0])
    var = np.array([500.0 ** 2])
    est_hi = photon.gamma_poisson_estimate(n_obs, p_c, mu, var, read_var=9.0)
    assert abs(est_hi[0] - 2000.0) / 2000.0 < 0.02
    # Weak channel p_c -> 0 -> stays near N_obs + mu, no explosion
    est_lo = photon.gamma_poisson_estimate(np.array([1.0]), np.array([0.001]),
                                           np.array([200.0]), np.array([20.0 ** 2]), read_var=9.0)
    assert np.isfinite(est_lo[0]) and 150.0 < est_lo[0] < 260.0


def test_green_quincunx_orientation_recovers_vertical_and_tilted_edge():
    yy, xx = np.mgrid[0:64, 0:64]
    pat = np.array([[0, 1], [1, 2]])
    # Vertical edge (angle = 0 deg: normal along x)
    v = np.where(xx >= 32, 0.8, 0.2).astype(float)
    theta, coh = kspace.green_quincunx_orientation(v, pat)
    band = (np.abs(xx - 32) <= 2) & (yy > 8) & (yy < 56)
    err = np.abs(np.angle(np.exp(2j * theta[band])) / 2)
    assert np.rad2deg(np.median(err)) < 5.0
    assert np.median(coh[band]) > 0.7


def test_spherical_diffuse_preserves_unit_norm_and_nonnegativity():
    rng = np.random.default_rng(0)
    q = np.abs(rng.normal(size=(3, 32, 32))) + 0.05
    q /= np.linalg.norm(q, axis=0, keepdims=True)
    out = fisherrao.spherical_diffuse(q, iters=5, kappa=0.1)
    assert np.all(out >= 0.0)
    np.testing.assert_allclose(np.linalg.norm(out, axis=0), 1.0, atol=1e-6)


def test_jacobian_s2_ratio_is_zero_on_collinear_colour_step():
    yy, xx = np.mgrid[0:48, 0:48]
    rgb = np.zeros((48, 48, 3))
    rgb[:, :24] = [0.8, 0.2, 0.1]
    rgb[:, 24:] = [0.1, 0.3, 0.9]
    ratio = isophote.jacobian_s2_ratio(rgb)
    assert float(np.percentile(ratio, 95)) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_phys.py -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `photon.py`, `kspace.py`, `fisherrao.py`, `isophote.py` and register in `gates.py`**

Create `experiments/moire/moire/gates/photon.py`:

```python
"""Gate 1: Quantum photon-thinning (Gamma-Poisson conjugacy in real electrons)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..cases import case
from ..cfa import colour_map, m_white
from ..metrics import psnr
from ..scenes import NEUTRAL, SCENES
from . import GateResult

GAIN_DB_MIN = 0.30
CLEAN_DROP_MAX = 0.05


def gamma_poisson_estimate(n_obs: np.ndarray, p_c: np.ndarray, mu: np.ndarray,
                           var_struct: np.ndarray, read_var: float = 0.0) -> np.ndarray:
    """Shifted Gamma-Poisson posterior mean E[N_mono | N_obs] in electron units."""
    mu_s = np.maximum(mu, 1e-3)
    vs = np.maximum(var_struct, 1e-3)
    # Effective shifted-Poisson read noise: treat read_var as extra background electrons
    n_eff = np.maximum(n_obs + read_var, 0.0)
    mu_eff = mu_s + read_var / np.maximum(p_c, 1e-3)
    alpha = (mu_eff * mu_eff) / vs
    beta = mu_eff / vs
    lam_post = (alpha + n_eff) / np.maximum(beta + p_c, 1e-6)
    n_mono = n_obs + (1.0 - p_c) * np.maximum(lam_post - read_var / np.maximum(p_c, 1e-3), 0.0)
    # Where p_c is strong and read_var small, blend cleanly with exact unshifted formula
    lam_pure = (mu_s * mu_s / vs + np.maximum(n_obs, 0.0)) / np.maximum(mu_s / vs + p_c, 1e-6)
    w_shift = read_var / (read_var + np.maximum(p_c * mu_s, 1e-6))
    return (1.0 - w_shift) * (n_obs + (1.0 - p_c) * lam_pure) + w_shift * n_mono


def _oracle_eval(scene_name: str, iso: float | None, n: int = 128) -> dict[str, float]:
    c = case(scene_name, 0, iso, n)
    rgb_full = SCENES[scene_name](0)
    o = (rgb_full.shape[0] - n) // 2
    rgb = rgb_full[o:o + n, o:o + n]
    t = np.minimum(c.truth, 1.0)
    cm = colour_map(c.cfa.pattern, c.cfa.v.shape)
    mw = m_white(c.cfa)
    # Survival probability p_c = raw_c / (3 * m_white * truth) so raw_c / p_c = 3 * mw * truth
    mono_sum = np.maximum(rgb.sum(axis=2), 1e-6)
    p_c = np.clip(np.take_along_axis(rgb, cm[..., None], 2)[..., 0] / mono_sum, 1e-4, 1.0)
    # Local prior mean & structural variance from oracle truth
    mu_sum = uniform_filter(mono_sum, 3)
    var_sum = np.maximum(uniform_filter((mono_sum - mu_sum) ** 2, 3), 1e-8)

    # (i) pure multiplicative
    mul = np.minimum((c.cfa.v / p_c) / (3.0 * mw), 1.0)
    # (ii) B's fixed RATIO_TRUST = 0.2 fade to additive/local mean
    f = 3.0 * p_c
    trust = (f * f) / (f * f + 0.2 * 0.2)
    add = (c.cfa.v + (1.0 - p_c) * mu_sum) / (3.0 * mw)
    fixed = np.minimum(trust * mul + (1.0 - trust) * add, 1.0)
    # (iii) Gamma-Poisson in real electron counts
    if iso is None:
        gp = mul
    else:
        g = float(iso)
        gp_e = gamma_poisson_estimate(c.cfa.v * g, p_c, mu_sum * g, var_sum * (g * g), read_var=9.0)
        gp = np.minimum((gp_e / g) / (3.0 * mw), 1.0)
    return {"mul": psnr(mul, t), "fixed": psnr(fixed, t), "gp": psnr(gp, t)}


def gate() -> GateResult:
    rl = _oracle_eval("red_light", 400)
    zp = _oracle_eval("zoneplate_colour", None)
    gain = rl["gp"] - max(rl["mul"], rl["fixed"])
    zp_drop = zp["mul"] - zp["gp"]
    alive = gain >= GAIN_DB_MIN and zp_drop <= CLEAN_DROP_MAX
    return GateResult(
        idea="1_photon",
        alive=alive,
        value=float(gain),
        threshold=GAIN_DB_MIN,
        detail={"red_light_400": rl, "zoneplate_clean": zp, "zp_drop_db": float(zp_drop)},
    )
```

Create `experiments/moire/moire/gates/kspace.py`:

```python
"""Gate 2: Green-quincunx orientation accuracy and oriented-slit carrier SNR."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from ..carrier import axis_carriers, wb_domain
from ..cases import case
from ..cfa import carriers, colour_map
from ..diffusion import BINOMIAL3
from ..scenes import SCENES
from . import GateResult

ANGLE_MAX_DEG = 10.0
SNR_GAIN_MIN = 1.25


def green_quincunx_orientation(v: np.ndarray, pattern: np.ndarray,
                               smooth: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Estimate edge normal angle theta in [-pi/2, pi/2) and coherence [0, 1]
    strictly from Green sites via diagonal differences on the quincunx lattice."""
    is_g = colour_map(pattern, v.shape) == 1
    g = np.where(is_g, v, 0.0)
    # Diagonal derivatives on the Green lattice: (y+1,x+1)-(y-1,x-1) and (y+1,x-1)-(y-1,x+1)
    k_d1 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], float) * 0.5
    k_d2 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], float) * 0.5
    d1 = np.where(is_g, convolve(g, k_d1, mode="mirror"), 0.0)  # (gx - gy)/sqrt(2)
    d2 = np.where(is_g, convolve(g, k_d2, mode="mirror"), 0.0)  # (gx + gy)/sqrt(2)
    gx = 0.5 * (d1 + d2)
    gy = 0.5 * (d2 - d1)
    # Interpolate squared tensor components from G sites (density 0.5) by Gaussian
    w = gaussian_filter(is_g.astype(float), smooth) + 1e-12
    jxx = gaussian_filter(gx * gx, smooth) / w
    jyy = gaussian_filter(gy * gy, smooth) / w
    jxy = gaussian_filter(gx * gy, smooth) / w
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)  # normal angle
    tr = jxx + jyy + 1e-12
    diff = np.hypot(jxx - jyy, 2.0 * jxy)
    coh = np.clip(diff / tr, 0.0, 1.0)
    return theta, coh


def _oriented_kernel(angle_rad: float, sig_perp: float = 0.65, sig_par: float = 2.0, r: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    # angle_rad is edge normal; parallel is perpendicular to normal
    u_perp = xx * ca + yy * sa
    u_par = -xx * sa + yy * ca
    k = np.exp(-0.5 * ((u_perp / sig_perp) ** 2 + (u_par / sig_par) ** 2))
    return k / k.sum()


def _slit_lowpass(a: np.ndarray, theta: np.ndarray, k_bank: int = 8) -> np.ndarray:
    angles = np.linspace(-np.pi / 2, np.pi / 2, k_bank, endpoint=False)
    res = np.zeros_like(a)
    wsum = np.zeros_like(a)
    for ang in angles:
        k = _oriented_kernel(ang)
        filt = convolve(a, k, mode="mirror")
        # Periodic raised-cosine steering weight
        d = np.cos(theta - ang) ** 2
        w = np.maximum(2.0 * d - 1.0, 0.0) ** 2
        res += w * filt
        wsum += w
    return res / np.maximum(wsum, 1e-12)


def gate() -> GateResult:
    # 1. Angle accuracy on non-45° quadrants of colour_edges (0°, 7°, 30°)
    n = 256
    c = case("colour_edges", 0, None, n)
    rgb_full = SCENES["colour_edges"](0)
    o = (rgb_full.shape[0] - n) // 2
    rgb = rgb_full[o:o + n, o:o + n]
    u = wb_domain(c.cfa)
    theta, _ = green_quincunx_orientation(u, c.cfa.pattern)

    # True edge locations in the 3 non-45° quadrants (q=0:0°, q=1:7°, q=2:30°)
    gy, gx = np.gradient(rgb.mean(axis=2))
    gmag = np.hypot(gy, gx)
    errs = []
    for q, ang_deg in ((0, 0.0), (1, 7.0), (2, 30.0)):
        qy, qx = divmod(q, 2)
        sl = (slice(qy * n // 2 + 8, (qy + 1) * n // 2 - 8),
              slice(qx * n // 2 + 8, (qx + 1) * n // 2 - 8))
        m = gmag[sl] > np.percentile(gmag[sl], 96)
        if m.any():
            true_rad = np.deg2rad(ang_deg)
            diff = np.abs(np.angle(np.exp(2j * (theta[sl][m] - true_rad))) / 2)
            errs.append(np.rad2deg(diff))
    med_err = float(np.median(np.concatenate(errs))) if errs else 90.0

    # 2. Carrier-to-leakage SNR of oriented slit vs isotropic BINOMIAL3 on C1
    snr_gains = []
    for name in ("colour_edges", "text_on_colour"):
        cc = case(name, 0, None, n)
        rgbf = SCENES[name](0)
        off = (rgbf.shape[0] - n) // 2
        rgbc = rgbf[off:off + n, off:off + n]
        g_wb = cc.cfa.neutral.max() / cc.cfa.neutral
        ur, ug, ub = rgbc[..., 0] * g_wb[0], rgbc[..., 1] * g_wb[1], rgbc[..., 2] * g_wb[2]
        true_c1 = (ur - 2 * ug + ub) / 4.0
        u_sc = wb_domain(cc.cfa)
        s1, _ = carriers(cc.cfa.pattern, u_sc.shape)
        th, _ = green_quincunx_orientation(u_sc, cc.cfa.pattern)
        prod = u_sc * s1
        iso_c1 = convolve(convolve(prod, BINOMIAL3[None, :], mode="mirror"), BINOMIAL3[:, None], mode="mirror")
        slit_c1 = _slit_lowpass(prod, th)
        err_iso = float(np.mean((iso_c1 - true_c1) ** 2))
        err_slit = float(np.mean((slit_c1 - true_c1) ** 2))
        snr_gains.append(err_iso / max(err_slit, 1e-12))

    mean_gain = float(np.mean(snr_gains))
    alive = med_err <= ANGLE_MAX_DEG and mean_gain >= SNR_GAIN_MIN
    return GateResult(
        idea="2_kspace",
        alive=alive,
        value=mean_gain,
        threshold=SNR_GAIN_MIN,
        detail={"med_angle_err_deg": round(med_err, 3), "snr_gains": snr_gains},
    )
```

Create `experiments/moire/moire/gates/fisherrao.py`:

```python
"""Gate 4: Fisher-Rao spherical geometry (S^2_+) vs Euclidean ratio diffusion."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from ..cases import case
from ..cfa import colour_map
from ..diffusion import conductance, diffuse
from ..scenes import SCENES
from . import GateResult

IMPROVE_MIN = 0.10  # >= 10% lower chromaticity error on saturated regions


def spherical_diffuse(q: np.ndarray, iters: int = 8, kappa: float = 0.15, dt: float = 0.2) -> np.ndarray:
    """Explicit geodesic Perona-Malik diffusion on S^2_+ (shape (3, H, W))."""
    out = q.astype(np.float64).copy()
    out = np.maximum(out, 0.0)
    out /= np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-12)
    for _ in range(iters):
        # Arc-length gradients via dot products along x and y
        dx = np.arccos(np.clip((out[:, :, 1:] * out[:, :, :-1]).sum(axis=0), -1.0, 1.0))
        dy = np.arccos(np.clip((out[:, 1:, :] * out[:, :-1, :]).sum(axis=0), -1.0, 1.0))
        gx = 1.0 / (1.0 + (dx / kappa) ** 2)
        gy = 1.0 / (1.0 + (dy / kappa) ** 2)
        fx = gx[None] * (out[:, :, 1:] - out[:, :, :-1])
        fy = gy[None] * (out[:, 1:, :] - out[:, :-1, :])
        d = np.zeros_like(out)
        d[:, :, :-1] += fx; d[:, :, 1:] -= fx
        d[:, :-1, :] += fy; d[:, 1:, :] -= fy
        # Project tangent update and retract onto S^2_+
        d -= (d * out).sum(axis=0, keepdims=True) * out
        out = np.maximum(out + dt * d, 0.0)
        out /= np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-12)
    return out


def _eval_scene(name: str, iso: float = 400, n: int = 128) -> dict[str, float]:
    c = case(name, 0, iso, n)
    rgbf = SCENES[name](0)
    o = (rgbf.shape[0] - n) // 2
    rgb = rgbf[o:o + n, o:o + n]
    cm = colour_map(c.cfa.pattern, c.cfa.v.shape)
    # Initial noisy channel planes via 3x3 masked box mean
    ch = []
    for k in (0, 1, 2):
        mk = (cm == k).astype(float)
        num = uniform_filter(np.where(cm == k, c.cfa.v, 0.0), 3)
        den = np.maximum(uniform_filter(mk, 3), 1e-6)
        ch.append(num / den)
    raw3 = np.stack(ch, axis=0)
    # True chromaticity simplex (r, g, b) / sum
    tsum = np.maximum(rgb.sum(axis=2), 1e-6)
    t_chrom = np.moveaxis(rgb / tsum[..., None], 2, 0)

    # (i) Euclidean ratio diffusion
    esum = np.maximum(raw3.sum(axis=0), 1e-4)
    er = np.clip(raw3 / esum[None], 0.0, 1.0)
    g_e, _ = conductance(er[0], er[2])
    e_diff = np.stack(diffuse([er[0], er[1], er[2]], g_e, 8), axis=0)
    e_diff = np.maximum(e_diff, 0.0)
    e_diff /= np.maximum(e_diff.sum(axis=0, keepdims=True), 1e-6)

    # (ii) Fisher-Rao S^2_+ geodesic diffusion
    psi = np.sqrt(np.maximum(raw3, 0.0))
    q0 = psi / np.maximum(np.linalg.norm(psi, axis=0, keepdims=True), 1e-6)
    q_diff = spherical_diffuse(q0, iters=8, kappa=0.15)
    s_chrom = q_diff * q_diff

    sat = (rgb.min(axis=2) / np.maximum(rgb.max(axis=2), 1e-6)) < 0.25
    sat &= (tsum > 0.05)
    err_e = float(np.sqrt(np.mean(((e_diff - t_chrom) ** 2)[:, sat])))
    err_s = float(np.sqrt(np.mean(((s_chrom - t_chrom) ** 2)[:, sat])))
    return {"err_euclid": err_e, "err_sphere": err_s, "improve": (err_e - err_s) / max(err_e, 1e-12)}


def gate() -> GateResult:
    rl = _eval_scene("red_light", 400)
    ce = _eval_scene("colour_edges", 400)
    imp = rl["improve"]
    return GateResult(
        idea="4_fisherrao",
        alive=imp >= IMPROVE_MIN,
        value=float(imp),
        threshold=IMPROVE_MIN,
        detail={"red_light": rl, "colour_edges": ce},
    )
```

Create `experiments/moire/moire/gates/isophote.py`:

```python
"""Gate 6: Does sigma_2(J) cleanly separate Bayer false-colour error from real edges/corners?"""
from __future__ import annotations

import numpy as np

from ..baselines import pixel_local_gains
from ..carrier import wb_domain
from ..cases import case
from ..cfa import carriers, colour_map
from ..diffusion import diffuse_carriers
from ..scenes import SCENES
from . import GateResult

RATIO_MIN = 2.0


def jacobian_s2_ratio(rgb: np.ndarray) -> np.ndarray:
    """Compute sigma_2(J) / (sigma_1(J) + 1e-4) for the 3x2 colour Jacobian J."""
    gy, gx = np.gradient(rgb, axis=(0, 1))  # each (H, W, 3)
    # J^T J is 2x2 symmetric: [[a, b], [b, c]]
    a = (gx * gx).sum(axis=2)
    c = (gy * gy).sum(axis=2)
    b = (gx * gy).sum(axis=2)
    tr = a + c
    disc = np.sqrt(np.maximum((a - c) ** 2 + 4.0 * b * b, 0.0))
    s1 = np.sqrt(np.maximum(0.5 * (tr + disc), 0.0))
    s2 = np.sqrt(np.maximum(0.5 * (tr - disc), 0.0))
    return s2 / (s1 + 1e-4)


def _rgb_from_B(cfa) -> np.ndarray:
    C1, C2, _ = diffuse_carriers(cfa)
    u = wb_domain(cfa)
    s1, s2 = carriers(cfa.pattern, u.shape)
    L = u - C1 * s1 - C2 * s2
    g = cfa.neutral.max() / cfa.neutral
    return np.stack([(L + C1 + C2) / g[0], (L - C1) / g[1], (L + C1 - C2) / g[2]], axis=2)


def gate() -> GateResult:
    ratios = {}
    for name in ("colour_edges", "zoneplate_colour", "text_on_colour", "texture"):
        c = case(name, 0, None, 128)
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        rgb_t = rgbf[o:o + 128, o:o + 128]
        rgb_b = _rgb_from_B(c.cfa)
        p95_t = float(np.percentile(jacobian_s2_ratio(rgb_t), 95))
        p95_b = float(np.percentile(jacobian_s2_ratio(rgb_b), 95))
        ratios[name] = {"truth_p95": p95_t, "B_p95": p95_b, "mult": p95_b / max(p95_t, 1e-6)}
    med_mult = float(np.median([v["mult"] for v in ratios.values()]))
    return GateResult(
        idea="6_isophote",
        alive=med_mult >= RATIO_MIN,
        value=med_mult,
        threshold=RATIO_MIN,
        detail=ratios,
    )
```

Update `experiments/moire/gates.py` to register `photon`, `kspace`, `fisherrao`, and `isophote`.

- [ ] **Step 4: Run tests to verify they pass**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_phys.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/gates/photon.py experiments/moire/moire/gates/kspace.py experiments/moire/moire/gates/fisherrao.py experiments/moire/moire/gates/isophote.py experiments/moire/gates.py experiments/moire/tests/test_gates_v2_phys.py
git commit -m "feat(moire): add photon, kspace, fisherrao and isophote premise gates"
```

---

### Task 3: Learning, Algebra, Information & Transport Gates (`3_selfboot`, `5_hankel`, `7_mdl`, `8_uot`)

**Files:**
- Create: [experiments/moire/moire/gates/selfboot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/selfboot.py)
- Create: [experiments/moire/moire/gates/hankel.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/hankel.py)
- Create: [experiments/moire/moire/gates/mdl.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/mdl.py)
- Create: [experiments/moire/moire/gates/uot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/gates/uot.py)
- Modify: [experiments/moire/gates.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/gates.py#L22-L40)
- Test: [experiments/moire/tests/test_gates_v2_alg.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_gates_v2_alg.py)

**Interfaces:**
- Consumes: `moire.cases.case`, `moire.cases.baseline`, `moire.cfa.load_dump`, `moire.metrics.psnr`, `moire.gates.kspace.green_quincunx_orientation`.
- Produces: `selfboot.gate()`, `hankel.gate()`, `mdl.gate()`, `uot.gate()`, plus reusable helpers `selfboot.fit_and_apply(...)`, `hankel.block_hankel_patches(...)`, `mdl.tile_lpc_bits(...)`, `uot.sinkhorn_g12(...)`.

- [ ] **Step 1: Write failing unit tests for the 4 learning/algebra/info/transport gates**

Create `experiments/moire/tests/test_gates_v2_alg.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_alg.py -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `selfboot.py`, `hankel.py`, `mdl.py`, `uot.py` and register in `gates.py`**

Create `experiments/moire/moire/gates/selfboot.py`:

```python
"""Gate 3: Self-bootstrapped internal scale learning via 4-phase re-mosaiced merge4."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..carrier import wb_domain
from ..cases import baseline, case
from ..cfa import Cfa, colour_map, load_dump, m_white
from ..compose import apply_clip_rule
from ..diffusion import diffusion_method
from ..metrics import psnr
from . import DATA, GateResult
from .kspace import green_quincunx_orientation

GAIN_DB_MIN = 0.50


def _merge4_rgb(cfa: Cfa) -> tuple[np.ndarray, np.ndarray]:
    h, w = cfa.v.shape
    by, bx = h // 2, w // 2
    p = cfa.pattern
    blk = cfa.v[: by * 2, : bx * 2].reshape(by, 2, bx, 2)
    r = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 0], axis=0)
    g = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 1], axis=0)
    b = np.mean([blk[:, ry, :, rx] for ry in range(2) for rx in range(2) if p[ry, rx] == 2], axis=0)
    rgb = np.stack([r, g, b], axis=2)
    w_arr = cfa.weights
    m = (rgb @ w_arr) / (w_arr.sum() * m_white(cfa))
    return rgb, m


def _buckets(u: np.ndarray, pattern: np.ndarray, n_ang: int = 4) -> np.ndarray:
    cm = colour_map(pattern, u.shape)
    theta, coh = green_quincunx_orientation(u, pattern)
    ang_bin = np.floor(((theta + np.pi / 2) / np.pi) * n_ang).astype(int) % n_ang
    is_edge = (coh > 0.35).astype(int)
    # 3 colours * (1 flat + n_ang edge orientations) = 3 * (1 + n_ang) buckets
    sub = np.where(is_edge == 1, 1 + ang_bin, 0)
    return cm * (1 + n_ang) + sub


def _patches5(u: np.ndarray) -> np.ndarray:
    pad = np.pad(u, 2, mode="reflect")
    win = sliding_window_view(pad, (5, 5)).reshape(-1, 25)
    # Normalise by local mean so ridge regression predicts dimensionless colour factor
    scale = np.maximum(win.mean(axis=1, keepdims=True), 1e-4)
    return np.concatenate([win / scale, np.ones((win.shape[0], 1))], axis=1), scale[:, 0]


def fit_and_apply(cfa: Cfa, lam: float = 1e-2, n_ang: int = 4) -> np.ndarray:
    """Train closed-form ridge filter bank on 4-phase re-mosaiced merge4, apply at full res."""
    rgb2, m2 = _merge4_rgb(cfa)
    g_wb = cfa.neutral.max() / cfa.neutral
    n_b = 3 * (1 + n_ang)
    xtx = np.zeros((n_b, 26, 26), dtype=np.float64)
    xty = np.zeros((n_b, 26), dtype=np.float64)

    phases = [np.roll(np.roll(cfa.pattern, dy, axis=0), dx, axis=1) for dy in (0, 1) for dx in (0, 1)]
    rng = np.random.default_rng(0)
    for pat in phases:
        cm = colour_map(pat, m2.shape)
        v_syn = np.take_along_axis(rgb2, cm[..., None], 2)[..., 0].copy()
        if cfa.noise is not None and (cfa.noise[0] > 0 or cfa.noise[1] > 0):
            # Merge4 has ~1/4 variance; add 3/4 of full-res variance to match SNR
            a, b = cfa.noise
            var_add = 0.75 * (a + b * np.maximum(v_syn, 0.0))
            v_syn = v_syn + rng.normal(size=v_syn.shape) * np.sqrt(np.maximum(var_add, 0.0))
        u_syn = v_syn * g_wb[cm]
        X, scale = _patches5(u_syn)
        y = (m2.ravel() / scale)
        bk = _buckets(u_syn, pat, n_ang).ravel()
        for k in range(n_b):
            sel = bk == k
            if sel.sum() < 8:
                continue
            Xk = X[sel]
            xtx[k] += Xk.T @ Xk
            xty[k] += Xk.T @ y[sel]

    reg = lam * np.eye(26)
    reg[-1, -1] = 1e-6
    W = np.zeros((n_b, 26))
    for k in range(n_b):
        if xtx[k, -1, -1] > 0:
            W[k] = np.linalg.solve(xtx[k] + reg, xty[k])
        else:
            W[k, 12] = 1.0  # identity fallback

    u = wb_domain(cfa)
    X_full, scale_full = _patches5(u)
    bk_full = _buckets(u, cfa.pattern, n_ang).ravel()
    pred = np.einsum("ij,ij->i", X_full, W[bk_full]) * scale_full
    return apply_clip_rule(cfa, pred.reshape(u.shape))


def gate() -> GateResult:
    wins = 0
    syn_detail = {}
    for name in ("bricks", "colour_edges", "zoneplate_colour", "texture"):
        gains = []
        for iso in (None, 400):
            c = case(name, 0, iso, 256)
            t = np.minimum(c.truth, 1.0)
            out = np.minimum(fit_and_apply(c.cfa), 1.0)
            p_sb = psnr(out, t)
            p_b = psnr(np.minimum(baseline("B_diffusion", name, 0, iso, 256), 1.0), t)
            p_pl = psnr(np.minimum(baseline("rust_pixel_local", name, 0, iso, 256), 1.0), t)
            gains.append(p_sb - max(p_b, p_pl))
        mg = float(np.mean(gains))
        syn_detail[name] = round(mg, 3)
        if mg >= GAIN_DB_MIN:
            wins += 1

    # Real-crop cross-scale test: 4x -> 2x merge4 ground truth
    real_gains = {}
    for stem in ("R0000486_windows", "R0000508_taillights", "R0000523_stripes"):
        pdir = DATA / "crops" / stem
        raw_stem = stem.split("_", 1)[0]
        cfa = load_dump(pdir, raw_stem)
        rgb2, m2 = _merge4_rgb(cfa)
        cm2 = colour_map(cfa.pattern, m2.shape)
        v2 = np.take_along_axis(rgb2, cm2[..., None], 2)[..., 0]
        cfa2 = Cfa(v2, cfa.pattern, cfa.neutral, v2 >= 1.0, cfa.weights, None)
        out_sb = np.minimum(fit_and_apply(cfa2), 1.0)
        out_b = np.minimum(diffusion_method(cfa2), 1.0)
        t2 = np.minimum(m2, 1.0)
        real_gains[stem] = round(psnr(out_sb, t2) - psnr(out_b, t2), 3)

    mean_real = float(np.mean(list(real_gains.values())))
    alive = wins >= 2 and mean_real >= 0.0
    return GateResult(
        idea="3_selfboot",
        alive=alive,
        value=float(wins),
        threshold=2.0,
        detail={"syn_gains_db": syn_detail, "real_4x_to_2x_vs_B_db": real_gains,
                "mean_real_db": round(mean_real, 3)},
    )
```

Create `experiments/moire/moire/gates/hankel.py`:

```python
"""Gate 5: Multi-channel block-Hankel numerical rank and batched SVD speed."""
from __future__ import annotations

import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..scenes import SCENES
from . import GateResult

ENERGY_MIN = 0.95
TIME_MAX = 0.50


def block_hankel_patches(rgb: np.ndarray, patch: int = 6, k: int = 3, stride: int = 4) -> np.ndarray:
    """For each strided (patch x patch x 3) patch, build a ((patch-k+1)^2, 3*k*k)
    multi-channel block-Hankel matrix. Default: (16, 27) per patch."""
    # Extract all k x k sub-windows first: (H-k+1, W-k+1, 3, k, k)
    sub = sliding_window_view(rgb, (k, k), axis=(0, 1))
    h0, w0 = sub.shape[:2]
    sub = sub.reshape(h0, w0, 3 * k * k)
    m = patch - k + 1  # 4 -> 16 rows
    # Group m x m shifted rows at stride
    blk = sliding_window_view(sub, (m, m), axis=(0, 1))[::stride, ::stride]
    n_p = blk.shape[0] * blk.shape[1]
    return blk.reshape(n_p, 3 * k * k, m * m).swapaxes(1, 2)


def gate() -> GateResult:
    energies = {}
    for name in ("weave", "bricks", "colour_edges", "zoneplate_colour"):
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        rgb = rgbf[o:o + 128, o:o + 128]
        H = block_hankel_patches(rgb, patch=6, k=3, stride=4)
        sv = np.linalg.svd(H, compute_uv=False)
        e3 = (sv[:, :3] ** 2).sum(axis=1) / np.maximum((sv ** 2).sum(axis=1), 1e-12)
        energies[name] = float(np.median(e3))

    # Benchmark 1 batched SVD pass on 256^2 at stride 4 (~3969 matrices of 16x27)
    dummy = np.random.default_rng(0).random((256, 256, 3))
    t0 = time.perf_counter()
    H256 = block_hankel_patches(dummy, patch=6, k=3, stride=4)
    np.linalg.svd(H256, full_matrices=False)
    dt = time.perf_counter() - t0

    key_min = min(energies["weave"], energies["colour_edges"])
    alive = key_min >= ENERGY_MIN and dt <= TIME_MAX
    return GateResult(
        idea="5_hankel",
        alive=alive,
        value=float(key_min),
        threshold=ENERGY_MIN,
        detail={"rank3_energy": energies, "svd_256_s": round(dt, 4), "n_matrices": int(H256.shape[0])},
    )
```

Create `experiments/moire/moire/gates/mdl.py`:

```python
"""Gate 7: Does 2D local LPC compressibility prefer sharp truth over both
blurry bilinear and Bayer-gridded pixel mode?"""
from __future__ import annotations

import numpy as np

from ..cases import baseline, case
from ..baselines import pixel as pixel_mode
from . import GateResult

GRID_OVERHEAD_MIN = 0.15


def tile_lpc_bits(img: np.ndarray, tile: int = 16, reg: float = 1e-6) -> float:
    """Mean 0.5*log2(var_residual + 1e-8) across non-overlapping tiles using a
    4-tap causal 2D linear predictor (W, N, NW, NE) + intercept."""
    h, w = img.shape
    ty, tx = h // tile, w // tile
    bits = []
    eye = reg * np.eye(5)
    for r in range(ty):
        for c in range(tx):
            p = img[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
            y = p[1:, 1:-1].ravel()
            X = np.column_stack([
                p[1:, :-2].ravel(),   # W
                p[:-1, 1:-1].ravel(), # N
                p[:-1, :-2].ravel(),  # NW
                p[:-1, 2:].ravel(),   # NE
                np.ones_like(y),
            ])
            w_coef = np.linalg.solve(X.T @ X + eye, X.T @ y)
            res = y - X @ w_coef
            bits.append(0.5 * np.log2(float(np.mean(res * res)) + 1e-8))
    return float(np.mean(bits))


def gate() -> GateResult:
    detail = {}
    overheads = []
    blur_wins = False
    for name in ("zoneplate_colour", "weave", "colour_edges", "texture"):
        c = case(name, 0, None, 128)
        t = np.minimum(c.truth, 1.0)
        bil = np.minimum(baseline("bilinear", name, 0, None, 128), 1.0)
        b_out = np.minimum(baseline("B_diffusion", name, 0, None, 128), 1.0)
        px = np.minimum(pixel_mode(c.cfa), 1.0)
        bt, bbil, bb, bpx = (tile_lpc_bits(x) for x in (t, bil, b_out, px))
        # Shift to positive bits relative to -13.28 floor (0.5*log2(1e-8))
        floor = 0.5 * np.log2(1e-8)
        oh = (bpx - bt) / max(bt - floor, 1e-6)
        overheads.append(oh)
        detail[name] = {"truth": round(bt, 3), "bilinear": round(bbil, 3),
                        "B": round(bb, 3), "pixel": round(bpx, 3), "grid_oh": round(oh, 3)}
        if name in ("zoneplate_colour", "weave") and bbil < bt:
            blur_wins = True
    mean_oh = float(np.mean(overheads))
    alive = (not blur_wins) and mean_oh >= GRID_OVERHEAD_MIN
    return GateResult(
        idea="7_mdl",
        alive=alive,
        value=mean_oh,
        threshold=GRID_OVERHEAD_MIN,
        detail={"blur_wins_on_zp_or_weave": blur_wins, "scenes": detail},
    )
```

Create `experiments/moire/moire/gates/uot.py`:

```python
"""Gate 8: Vectorized radius-1 unbalanced optimal transport (Sinkhorn) between G1 and G2."""
from __future__ import annotations

import time

import numpy as np

from ..cases import case
from ..metrics import psnr
from ..scenes import SCENES
from . import GateResult

GAIN_DB_MIN = 1.0
TIME_MAX = 0.50


def sinkhorn_g12(g1: np.ndarray, g2: np.ndarray, iters: int = 5,
                 eps: float = 0.05, rho: float = 0.5) -> np.ndarray:
    """Vectorized radius-1 UOT midpoint barycenter between two planes shifted by
    (+1, -1) in full-res coords (half-block apart). Computes a 3x3 local
    Sinkhorn plan at every block in O(9*N*iters)."""
    # Offsets (dy, dx) in {-1, 0, 1}^2; Euclidean transport cost d^2 / 2
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    costs = np.array([(dy * dy + dx * dx) * 0.5 for dy, dx in offsets], dtype=np.float64)
    K = np.exp(-costs / eps)  # (9,)
    tau = rho / (rho + eps)

    a = np.maximum(g1, 1e-4)
    b = np.maximum(g2, 1e-4)
    u = np.ones_like(a)
    v = np.ones_like(b)

    def _conv(x: np.ndarray, flip: bool = False) -> np.ndarray:
        pad = np.pad(x, 1, mode="edge")
        h, w = x.shape
        acc = np.zeros_like(x)
        for idx, (dy, dx) in enumerate(offsets):
            sy = 1 - dy if flip else 1 + dy
            sx = 1 - dx if flip else 1 + dx
            acc += K[idx] * pad[sy:sy + h, sx:sx + w]
        return acc

    for _ in range(iters):
        Kv = np.maximum(_conv(v, False), 1e-12)
        u = (a / Kv) ** tau
        Ktu = np.maximum(_conv(u, True), 1e-12)
        v = (b / Ktu) ** tau

    # Midpoint displacement interpolation: transport mass from each pair (i, j) to midpoint
    pad_v = np.pad(v, 1, mode="edge")
    h, w = a.shape
    num = np.zeros_like(a)
    for idx, (dy, dx) in enumerate(offsets):
        vj = pad_v[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        pij = u * K[idx] * vj
        # Deposit at midpoint via bilinear split between (0,0) and (dy,dx)
        num += pij * 0.5
        # Shifted half-deposit
        sy, sx = 1 - dy, 1 - dx
        pad_p = np.pad(pij, 1, mode="edge")
        num += pad_p[sy:sy + h, sx:sx + w] * 0.5
    return num


def gate() -> GateResult:
    gains = {}
    for name in ("neutral_detail", "colour_edges"):
        rgbf = SCENES[name](0)
        o = (rgbf.shape[0] - 128) // 2
        g_true = rgbf[o:o + 128, o:o + 128, 1]
        g1 = g_true[0::2, 1::2]
        g2 = g_true[1::2, 0::2]
        # True midpoint at block centres (average of the two diagonal sites' truth)
        mid_true = 0.5 * (g_true[0::2, 0::2] + g_true[1::2, 1::2])
        bil = 0.5 * (g1 + g2)
        uot_mid = sinkhorn_g12(g1, g2, iters=5, eps=0.05, rho=0.5)
        gy, gx = np.gradient(mid_true)
        em = np.hypot(gy, gx)
        edge = em >= np.percentile(em, 80)
        gains[name] = float(psnr(uot_mid[edge], mid_true[edge]) - psnr(bil[edge], mid_true[edge]))

    # Speed check on 256^2 (half-res block planes are 128^2, full-res planes 256^2)
    rng = np.random.default_rng(0)
    a256, b256 = rng.random((256, 256)) + 0.1, rng.random((256, 256)) + 0.1
    t0 = time.perf_counter()
    sinkhorn_g12(a256, b256, iters=5)
    dt = time.perf_counter() - t0

    best_gain = max(gains.values())
    alive = best_gain >= GAIN_DB_MIN and dt <= TIME_MAX
    return GateResult(
        idea="8_uot",
        alive=alive,
        value=float(best_gain),
        threshold=GAIN_DB_MIN,
        detail={"edge_gains_db": gains, "time_256_s": round(dt, 4)},
    )
```

Update `experiments/moire/gates.py` to include all 10 new gates (`hdr_clip`, `diffraction`, `photon`, `kspace`, `fisherrao`, `isophote`, `selfboot`, `hankel`, `mdl`, `uot`) and add a `"v2"` alias or let `uv run python gates.py hdr_clip diffraction photon kspace fisherrao isophote selfboot hankel mdl uot` run them cleanly.

- [ ] **Step 4: Run tests to verify they pass**

Run (from `experiments/moire`): `uv run pytest tests/test_gates_v2_alg.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/gates/selfboot.py experiments/moire/moire/gates/hankel.py experiments/moire/moire/gates/mdl.py experiments/moire/moire/gates/uot.py experiments/moire/gates.py experiments/moire/tests/test_gates_v2_alg.py
git commit -m "feat(moire): add selfboot, hankel, mdl and uot premise gates"
```

---

### Task 4: Run All Ten Gates and Checkpoint

**Files:**
- Modify (runtime output): [experiments/moire/results/gates.csv](file:///Users/henry/sandbox/gr-mc/experiments/moire/results/gates.csv)

- [ ] **Step 1: Run all 10 new gates back-to-back**

Run (from `experiments/moire`):
```bash
uv run python gates.py hdr_clip diffraction photon kspace fisherrao isophote selfboot hankel mdl uot
```
Expected: All 10 complete in < 5 minutes total, printing `ALIVE` or `KILLED` with exact metric value vs threshold and appending rows to `results/gates.csv`.

- [ ] **Step 2: Commit `results/gates.csv` and present the Gate Verdict Table to the user**

```bash
git add experiments/moire/results/gates.csv
git commit -m "data(moire): record round-2 gate verdicts for nine paradigms"
```

> [!IMPORTANT]
> **Gate Checkpoint:** Stop and present the 10-row gate table to the user. Every `KILLED` paradigm skips its implementation task in Phases 2–3 completely.

---

## Phase 2: Conditional Harness Hooks (Only If `9a_hdr_clip` or `9b_diffraction` Survives)

### Task 5: Conditional Hooks (`hdr_clip` invariant, `Case.clamp`, `clipped_highlights`, `diffraction_f8`)

> [!NOTE]
> Skip the `9a` sub-steps if `9a_hdr_clip` was killed at gate. Skip the `9b` sub-steps if `9b_diffraction` was killed at gate. Skip Task 5 entirely if both were killed.

**Files:**
- Modify: [experiments/moire/moire/cases.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/cases.py#L24-L44) (if `9a` alive)
- Modify: [experiments/moire/moire/invariants.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/invariants.py#L70-L96) (if `9a` alive)
- Modify: [experiments/moire/moire/ideas/__init__.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/__init__.py#L13-L25) (if `9a` alive)
- Modify: [experiments/moire/ladder.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/ladder.py#L47-L59) (if `9a` alive)
- Modify: [experiments/moire/moire/cfa.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/cfa.py#L20-L32) (if `9b` alive)
- Modify: [experiments/moire/moire/scenes.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/scenes.py#L249-L290)
- Test: [experiments/moire/tests/test_hooks_v2.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_hooks_v2.py)

- [ ] **Step 1: Write failing tests for conditional hooks (`hdr_clip_rule`, `Case.clamp`, `clipped_highlights`, `diffraction_f8`)**

```python
from __future__ import annotations

import numpy as np

from moire import invariants
from moire.cases import case


def test_clipped_highlights_case_has_partial_clip_mask_and_unclamped_truth():
    c = case("clipped_highlights", 0, None, 128)
    assert c.clamp is False
    assert "partial_clip" in c.masks
    assert c.masks["partial_clip"].sum() > 100
    assert float(c.truth.max()) > 1.15


def test_hdr_clip_invariant_accepts_smooth_headroom():
    from moire.baselines import merge4_up

    res = invariants.check(merge4_up, hdr_clip=True)
    assert res["clip_rule"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run (from `experiments/moire`): `uv run pytest tests/test_hooks_v2.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement minimal hooks**

- In `moire/cases.py`: add `clamp: bool = True` to `Case`.
- In `ladder.py`: in `score_case`, clamp `out`, `t`, and `bases` only when `c.clamp` is `True`; in `t0`, pass `hdr_clip=idea.hdr_clip` to `invariants.check`.
- In `moire/ideas/__init__.py`: add `hdr_clip: bool = False` to `Idea`.
- In `moire/invariants.py`: add `hdr_clip_rule(method)`:
  - Tests a flat fully clipped block (`rgb = 3.0 * NEUTRAL` → all channels clipped) outputs `>= 0.999` with spread `< 1e-3`;
  - Tests a flat partially clipped block (`rgb = 1.2 * NEUTRAL` → G clipped, R/B linear) outputs finite values with `grid < 0.01`;
  - Tests monotonicity across a `0.8 → 1.3` neutral ramp.
- In `moire/scenes.py`: add `clipped_highlights(seed)` (neutral sky ramp `0.7..1.45 * NEUTRAL` in top half + saturated red/amber lights clipping R ahead of G/B in bottom half) and register its `Case` with `clamp=False` and `masks={"partial_clip": ...}`.
- (If `9b` alive): add `f_number: float | None = None` to `Cfa` and `diffraction_f8` scene convolving R/G/B with Airy-matched Gaussian sigmas `(0.95, 0.81, 0.69)` photosites.

- [ ] **Step 4: Run tests to verify they pass**

Run (from `experiments/moire`): `uv run pytest tests/test_hooks_v2.py tests/test_invariants.py tests/test_ladder.py -v`
Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/cases.py experiments/moire/moire/invariants.py experiments/moire/moire/ideas/__init__.py experiments/moire/ladder.py experiments/moire/moire/scenes.py experiments/moire/tests/test_hooks_v2.py
git commit -m "feat(moire): add conditional harness hooks for round-2 survivors"
```

---

## Phase 3: Climbing Surviving Paradigms (Fast-to-Heavy Order)

> [!IMPORTANT]
> For **each** task below (Tasks 6–15):
> 1. **Check `results/gates.csv` first — if the idea was `KILLED` at gate, mark the task skipped and move to the next survivor.**
> 2. Write failing unit tests first (TDD), verify they fail, implement the module under `experiments/moire/moire/ideas/`, verify tests pass.
> 3. Run `uv run python ladder.py <name> t0` (must pass all invariants and ≤ 1.0 s per 256²).
> 4. Run `uv run python ladder.py <name> tune '<settings json>'` (≤ 6 initial settings, ≤ 12 runs total).
> 5. If `T1` misses, diagnose the root cause and apply **at most 1 revision** (test first!), then re-run `t0` and `tune`. A second `T1` miss **parks** the idea (commit the code & numbers and move on).
> 6. If `T1` passes, launch `uv run python ladder.py <name> t2 '<best json>'` in the background while starting the next survivor.

### Task 6: Idea `9a_hdr_clip` — CFA-as-HDR-Bracket

**Files:**
- Create: [experiments/moire/moire/ideas/hdr_clip.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/hdr_clip.py)
- Test: [experiments/moire/tests/test_idea_hdr_clip.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_hdr_clip.py)

**Interfaces:**
- Consumes: `moire.diffusion.diffused_products`, `moire.carrier.ratios`, `moire.carrier.wb_domain`, `moire.cfa.colour_map`, `moire.compose.wb_gains`.
- Produces: `hdr_clip_method(cfa: Cfa, steps: int = 12, sigma: float = 1.5) -> np.ndarray`, registered as `Idea("hdr_clip", ..., hdr_clip=True)`.

- [ ] **Step 1: Write failing test (`test_idea_hdr_clip.py`)**

```python
from __future__ import annotations

import numpy as np

from moire import invariants
from moire.cases import case
from moire.ideas.hdr_clip import hdr_clip_method
from moire.metrics import psnr_masked


def test_hdr_clip_invariants():
    fails = {k: v for k, v in invariants.check(hdr_clip_method, hdr_clip=True).items() if v}
    assert not fails, fails


def test_hdr_clip_recovers_partially_clipped_headroom():
    c = case("clipped_highlights", 0, None, 128)
    out = hdr_clip_method(c.cfa)
    m = c.masks["partial_clip"]
    assert psnr_masked(out, c.truth, m) > 25.0
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_hdr_clip.py -v`

- [ ] **Step 3: Implement `moire/ideas/hdr_clip.py`**

Key mechanics:
1. Run `B_diffusion` (`diffused_products`) to obtain `(c1, c2)` and base output `out` on all unclipped blocks.
2. Build `unclip_ok = ~blocks_of(cfa.clipped)` mask and diffuse `(c1, c2)` inward into partially clipped blocks for `steps` Jacobi/harmonic steps (keeping `unclip_ok` sites pinned to their exact values).
3. On each partially clipped block, compute per-channel white-balanced factors `f_R = 1 + c1 + c2`, `f_G = 1 - c1`, `f_B = 1 + c1 - c2`; estimate `L` strictly from the *unclipped* sites in that block via `u_i / max(f_i, 0.1)`, weight to mono using `cfa.weights / wb_gains`, and keep fully clipped blocks (no unclipped sites) at `max(1.0, merge4_up)`.
4. Register `Idea("hdr_clip", hdr_clip_method, home=("clipped_highlights", "red_light"), bar=_bar, base="rust_pixel_edge", extra=("psnr_masked:partial_clip",), hdr_clip=True)`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_hdr_clip.py -v
uv run python ladder.py hdr_clip t0
uv run python ladder.py hdr_clip tune '[{"steps":6,"sigma":1.0},{"steps":12,"sigma":1.0},{"steps":20,"sigma":1.0},{"steps":6,"sigma":2.0},{"steps":12,"sigma":2.0},{"steps":20,"sigma":2.0}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/hdr_clip.py experiments/moire/tests/test_idea_hdr_clip.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 9a_hdr_clip partially-clipped highlight recovery"
```

---

### Task 7: Idea `1_photon` — Quantum Photon-Thinning Inversion

**Files:**
- Create: [experiments/moire/moire/ideas/photon.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/photon.py)
- Test: [experiments/moire/tests/test_idea_photon.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_photon.py)

**Interfaces:**
- Consumes: `moire.diffusion.diffused_products`, `moire.carrier.ratios`, `moire.gates.photon.gamma_poisson_estimate`, `moire.noise.estimate_noise`.
- Produces: `photon_method(cfa: Cfa, prior_k: float = 1.0, cv_min: float = 0.05) -> np.ndarray`, registered as `Idea("photon", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_photon.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.cases import baseline, case
from moire.ideas.photon import photon_method
from moire.metrics import psnr


def test_photon_invariants():
    fails = {k: v for k, v in invariants.check(photon_method).items() if v}
    assert not fails, fails


def test_photon_improves_noisy_red_light():
    c = case("red_light", 0, 400, 128)
    out = photon_method(c.cfa)
    ref = baseline("rust_pixel_edge", "red_light", 0, 400, 128)
    assert psnr(out.clip(max=1.0), c.truth.clip(max=1.0)) >= psnr(ref.clip(max=1.0), c.truth.clip(max=1.0))
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_photon.py -v`

- [ ] **Step 3: Implement `moire/ideas/photon.py`**

Key mechanics:
1. Run `diffused_products(cfa)` to obtain diffused `(base, P1, Ph, Pv)` and hue ratios `(c1, c2)`.
2. Compute survival fraction `p_c` in raw units from `(c1, c2)` and `wb_gains(cfa)`.
3. Read `(a, b) = cfa.noise if cfa.noise is not None else estimate_noise(cfa)`. When `b <= 0` (noiseless), return `B`'s output cleanly (exact noiseless parity).
4. When noisy (`b > 0`), set electron gain `g = 1.0 / b`, read variance `read_var = a * g * g`. Estimate local prior mean `mu` and debiased structural variance `var_struct = np.maximum(local_var - noise_var, (cv_min * mu) ** 2) / prior_k` from a 3×3 window of pilot luminance `base`, apply `gamma_poisson_estimate`, convert back to mono via `(w_R*(1+c1+c2) + w_G*(1-c1) + w_B*(1+c1-c2))` ratio, and apply `apply_clip_rule`.
5. Register `Idea("photon", photon_method, home=("red_light", "colour_edges", "zoneplate_colour"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_photon.py -v
uv run python ladder.py photon t0
uv run python ladder.py photon tune '[{"prior_k":0.5,"cv_min":0.03},{"prior_k":1.0,"cv_min":0.03},{"prior_k":2.0,"cv_min":0.03},{"prior_k":0.5,"cv_min":0.1},{"prior_k":1.0,"cv_min":0.1},{"prior_k":2.0,"cv_min":0.1}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/photon.py experiments/moire/tests/test_idea_photon.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 1_photon quantum photon-thinning inversion"
```

---

### Task 8: Idea `4_fisherrao` — Fisher–Rao Spherical Information Geometry ($S^2_+$)

**Files:**
- Create: [experiments/moire/moire/ideas/fisherrao.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/fisherrao.py)
- Test: [experiments/moire/tests/test_idea_fisherrao.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_fisherrao.py)

**Interfaces:**
- Consumes: `moire.gates.fisherrao.spherical_diffuse`, `moire.cfa.colour_map`, `moire.cfa.m_white`, `moire.compose.apply_clip_rule`.
- Produces: `fisherrao_method(cfa: Cfa, kappa: float = 0.15, tau: float = 0.08) -> np.ndarray`, registered as `Idea("fisherrao", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_fisherrao.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.fisherrao import fisherrao_method


def test_fisherrao_invariants():
    fails = {k: v for k, v in invariants.check(fisherrao_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_fisherrao.py -v`

- [ ] **Step 3: Implement `moire/ideas/fisherrao.py`**

Key mechanics:
1. Build weighted channel planes via mirror-symmetric masked `BINOMIAL3` lowpass on unclipped sites; shift by small `d` (`1e-4`) before `sqrt` so dark zero-mean noise stays unbiased and smooth.
2. Form unit chromaticity $\mathbf{q}_0 \in S^2_+$, run `spherical_diffuse(q0, iters=6, kappa=kappa)` (mirror-symmetric, phase-invariant).
3. At each photosite of colour $c$, let $\psi_c = \sqrt{\max(w_c v_c + d, 0)}$ and local pilot $\sqrt{m_{\text{loc}}} = \|\boldsymbol{\psi}_{\text{loc}}\|_2$. Compute Fisher-weighted estimate:
   $$\widehat{\sqrt{m}} = \frac{q_c\,\psi_c + \tau\,\sqrt{m_{\text{loc}}}}{q_c^2 + \tau}$$
   Square back, subtract `3 * d` (weighted), divide by `weights.sum() * m_white(cfa)`, and apply `apply_clip_rule`. (Check flat-colour exactness so `flat_colour_borders` passes to `< 1e-3`.)
4. Register `Idea("fisherrao", fisherrao_method, home=("red_light", "colour_edges", "text_on_colour"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_fisherrao.py -v
uv run python ladder.py fisherrao t0
uv run python ladder.py fisherrao tune '[{"kappa":0.08,"tau":0.04},{"kappa":0.15,"tau":0.04},{"kappa":0.3,"tau":0.04},{"kappa":0.08,"tau":0.12},{"kappa":0.15,"tau":0.12},{"kappa":0.3,"tau":0.12}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/fisherrao.py experiments/moire/tests/test_idea_fisherrao.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 4_fisherrao spherical geometry mono conversion"
```

---

### Task 9: Idea `2_kspace` — Steerable K-Space Parallel-Track Demodulation

**Files:**
- Create: [experiments/moire/moire/ideas/kspace.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/kspace.py)
- Test: [experiments/moire/tests/test_idea_kspace.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_kspace.py)

**Interfaces:**
- Consumes: `moire.gates.kspace.green_quincunx_orientation`, `moire.carrier.axis_carriers`, `moire.carrier.from_products`, `moire.carrier.wb_domain`, `moire.compose.compose`, `moire.compose.wb_gains`, `moire.compose.apply_clip_rule`.
- Produces: `kspace_method(cfa: Cfa, sigma_along: float = 2.0, coh_k: float = 0.5) -> np.ndarray`, registered as `Idea("kspace", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_kspace.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.kspace import kspace_method


def test_kspace_invariants():
    fails = {k: v for k, v in invariants.check(kspace_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_kspace.py -v`

- [ ] **Step 3: Implement `moire/ideas/kspace.py`**

Key mechanics:
1. Compute `u = wb_domain(cfa)` and colour-blind Green-quincunx `(theta, coh) = green_quincunx_orientation(u, cfa.pattern)`.
2. Demodulate `(u, u*s1, 2*u*h, 2*u*vv)` using a mirror-symmetric bank of 8 oriented slit kernels (`sig_perp = 0.65`, `sig_par = sigma_along`), blended with isotropic `BINOMIAL3` by `w_dir = coh ** coh_k` so flat/corner areas stay isotropic and clean.
3. Combine `Ph` and `Pv` weighting by how far each carrier sits from the local luminance spoke (`sin^2(theta)` for `Ph` at $(\pi, 0)$, `cos^2(theta)` for `Pv` at $(0, \pi)$) combined with local calmness.
4. Run 5 light Perona–Malik steps from `B`'s conductance, convert via `from_products` + `compose` + `apply_clip_rule`.
5. Register `Idea("kspace", kspace_method, home=("colour_edges", "text_on_colour", "zoneplate_colour"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_kspace.py -v
uv run python ladder.py kspace t0
uv run python ladder.py kspace tune '[{"sigma_along":1.5,"coh_k":0.5},{"sigma_along":2.5,"coh_k":0.5},{"sigma_along":3.5,"coh_k":0.5},{"sigma_along":1.5,"coh_k":1.5},{"sigma_along":2.5,"coh_k":1.5},{"sigma_along":3.5,"coh_k":1.5}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/kspace.py experiments/moire/tests/test_idea_kspace.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 2_kspace steerable parallel-track demodulation"
```

---

### Task 10: Idea `3_selfboot` — Self-Bootstrapped Internal Scale Learning

**Files:**
- Create: [experiments/moire/moire/ideas/selfboot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/selfboot.py)
- Test: [experiments/moire/tests/test_idea_selfboot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_selfboot.py)

**Interfaces:**
- Consumes: `moire.gates.selfboot._merge4_rgb`, `moire.gates.kspace.green_quincunx_orientation`, `moire.compose.apply_clip_rule`.
- Produces: `selfboot_method(cfa: Cfa, lam: float = 1e-2, n_ang: int = 4) -> np.ndarray`, registered as `Idea("selfboot", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_selfboot.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.selfboot import selfboot_method


def test_selfboot_invariants():
    fails = {k: v for k, v in invariants.check(selfboot_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_selfboot.py -v`

- [ ] **Step 3: Implement `moire/ideas/selfboot.py`**

Key mechanics:
1. Make bucketing and noise seeding **strictly mirror-invariant** (so `phase_invariance` passes to `1e-6`): augment each training patch with its horizontal flip (and mirrored angle bin), and use a deterministic mirror-symmetric noise addition (or analytic noise-variance ridge diagonal `lam_noise = 0.75 * mean(var)` added directly to `X^T X`, which is *both* faster and 100% deterministic/mirror-invariant!!).
2. Predict WB-normalised colour factor `f = u / L` (using exact `merge4` `L` and `u`), recover mono via `u / f` with `B`'s safe `RATIO_TRUST` fade to local additive estimate on weak sites, then apply `apply_clip_rule`.
3. Register `Idea("selfboot", selfboot_method, home=("bricks", "facade", "colour_edges", "text_on_colour"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_selfboot.py -v
uv run python ladder.py selfboot t0
uv run python ladder.py selfboot tune '[{"lam":0.001,"n_ang":2},{"lam":0.01,"n_ang":2},{"lam":0.1,"n_ang":2},{"lam":0.001,"n_ang":4},{"lam":0.01,"n_ang":4},{"lam":0.1,"n_ang":4}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/selfboot.py experiments/moire/tests/test_idea_selfboot.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 3_selfboot internal scale-invariant gain bank"
```

---

### Task 11: Idea `6_isophote` — Zero-Second-Singular-Value Isophote Locking

**Files:**
- Create: [experiments/moire/moire/ideas/isophote.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/isophote.py)
- Test: [experiments/moire/tests/test_idea_isophote.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_isophote.py)

**Interfaces:**
- Consumes: `moire.diffusion.diffuse_carriers`, `moire.carrier.wb_domain`, `moire.cfa.carriers`, `moire.compose.compose`, `moire.compose.wb_gains`, `moire.compose.apply_clip_rule`.
- Produces: `isophote_method(cfa: Cfa, step: float = 0.05, iters: int = 5) -> np.ndarray`, registered as `Idea("isophote", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_isophote.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.isophote import isophote_method


def test_isophote_invariants():
    fails = {k: v for k, v in invariants.check(isophote_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_isophote.py -v`

- [ ] **Step 3: Implement `moire/ideas/isophote.py`**

Key mechanics:
1. Initialise `(C1, C2)` from `diffuse_carriers(cfa)` (exact data fidelity to raw sites via `L = u - C1*s1 - C2*s2`).
2. For `iters` steps, compute implied `(R, G, B)` in WB domain (`L+C1+C2`, `L-C1`, `L+C1-C2`), compute central gradients `(\nabla R, \nabla G, \nabla B)`, and evaluate the exact analytic adjoint gradient of the normalized wedge-product energy
   $$E = \sum_x \frac{(\nabla R \times \nabla G)^2 + (\nabla G \times \nabla B)^2 + (\nabla B \times \nabla R)^2}{\|\nabla R\|^2 + \|\nabla G\|^2 + \|\nabla B\|^2 + 10^{-4}}$$
   with respect to `(C1, C2)` using divergence (mirror-symmetric so `phase_invariance` holds identically!).
3. Step `(C1, C2)` with step size `step` (backtracking/clipped to prevent overshoot), then call `compose` + `apply_clip_rule`.
4. Register `Idea("isophote", isophote_method, home=("colour_edges", "text_on_colour", "zoneplate_colour"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_isophote.py -v
uv run python ladder.py isophote t0
uv run python ladder.py isophote tune '[{"step":0.02,"iters":3},{"step":0.05,"iters":3},{"step":0.1,"iters":3},{"step":0.02,"iters":8},{"step":0.05,"iters":8},{"step":0.1,"iters":8}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/isophote.py experiments/moire/tests/test_idea_isophote.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 6_isophote collinear-gradient isophote locking"
```

---

### Task 12: Idea `7_mdl` — Two-Part MDL / Autoregressive LPC Compressibility

**Files:**
- Create: [experiments/moire/moire/ideas/mdl.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/mdl.py)
- Test: [experiments/moire/tests/test_idea_mdl.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_mdl.py)

**Interfaces:**
- Consumes: `moire.diffusion.diffuse_carriers`, `moire.carrier.wb_domain`, `moire.cfa.carriers`, `moire.compose.compose`, `moire.compose.wb_gains`, `moire.compose.apply_clip_rule`.
- Produces: `mdl_method(cfa: Cfa, lam_c: float = 0.05, tile: int = 16) -> np.ndarray`, registered as `Idea("mdl", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_mdl.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.mdl import mdl_method


def test_mdl_invariants():
    fails = {k: v for k, v in invariants.check(mdl_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_mdl.py -v`

- [ ] **Step 3: Implement `moire/ideas/mdl.py`**

Key mechanics:
1. Initialise `(C1, C2)` from `diffuse_carriers(cfa)`.
2. Alternate 3 outer rounds:
   - Fit a **mirror-symmetric 4-neighbour non-causal linear predictor** `(W, E, N, S)` per tile of size `tile` (symmetric `(W+E)/2`, `(N+S)/2`, plus diagonal `(NW+NE+SW+SE)/4` — 3 symmetric taps, so `phase_invariance` holds identically!) on the current luminance `L = u - C1*s1 - C2*s2`.
   - Take 2 gradient steps on `(C1, C2)` minimizing the LPC prediction residual `||L - P(L)||^2` plus sparse Huber gain-code penalty `lam_c * huber(∇C1, ∇C2)`.
3. Convert `(C1, C2)` via `compose` + `apply_clip_rule`.
4. Register `Idea("mdl", mdl_method, home=("zoneplate_colour", "weave", "colour_edges"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_mdl.py -v
uv run python ladder.py mdl t0
uv run python ladder.py mdl tune '[{"lam_c":0.01,"tile":16},{"lam_c":0.05,"tile":16},{"lam_c":0.2,"tile":16},{"lam_c":0.01,"tile":32},{"lam_c":0.05,"tile":32},{"lam_c":0.2,"tile":32}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/mdl.py experiments/moire/tests/test_idea_mdl.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 7_mdl autoregressive LPC compressibility"
```

---

### Task 13: Idea `5_hankel` — Structured Low-Rank Block-Hankel Completion (ALOHA)

**Files:**
- Create: [experiments/moire/moire/ideas/hankel.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/hankel.py)
- Test: [experiments/moire/tests/test_idea_hankel.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_hankel.py)

**Interfaces:**
- Consumes: `moire.gates.hankel.block_hankel_patches`, `moire.diffusion.diffuse_carriers`, `moire.cfa.colour_map`, `moire.compose.apply_clip_rule`.
- Produces: `hankel_method(cfa: Cfa, tau: float = 0.02, iters: int = 2) -> np.ndarray`, registered as `Idea("hankel", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_hankel.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.hankel import hankel_method


def test_hankel_invariants():
    fails = {k: v for k, v in invariants.check(hankel_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_hankel.py -v`

- [ ] **Step 3: Implement `moire/ideas/hankel.py`**

Key mechanics:
1. Initialise full-res WB RGB from `B_diffusion` (`diffuse_carriers`), enforcing exact raw photosites at observed positions.
2. For `iters` iterations (2–3): extract strided $6\times 6$ multi-channel block-Hankel matrices (mirror-padded so border stride symmetry preserves `phase_invariance`), run batched SVD singular-value soft-thresholding (`s = np.maximum(s - tau * s[:, :1], 0)` keeping rank ≤ 4), average back to the RGB grid, and project observed sites back to exact raw values.
3. Read off local channel ratios `(C1, C2)` from the completed RGB, convert via `compose` + `apply_clip_rule`.
4. Register `Idea("hankel", hankel_method, home=("weave", "bricks", "zoneplate_colour", "colour_edges"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_hankel.py -v
uv run python ladder.py hankel t0
uv run python ladder.py hankel tune '[{"tau":0.01,"iters":2},{"tau":0.03,"iters":2},{"tau":0.08,"iters":2},{"tau":0.01,"iters":3},{"tau":0.03,"iters":3},{"tau":0.08,"iters":3}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/hankel.py experiments/moire/tests/test_idea_hankel.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 5_hankel structured low-rank completion"
```

---

### Task 14: Idea `8_uot` — Radius-1 Unbalanced Optimal Transport

**Files:**
- Create: [experiments/moire/moire/ideas/uot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/uot.py)
- Test: [experiments/moire/tests/test_idea_uot.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_uot.py)

**Interfaces:**
- Consumes: `moire.gates.uot.sinkhorn_g12`, `moire.cfa.colour_map`, `moire.compose.apply_clip_rule`.
- Produces: `uot_method(cfa: Cfa, eps: float = 0.05, rho: float = 0.5) -> np.ndarray`, registered as `Idea("uot", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_uot.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.uot import uot_method


def test_uot_invariants():
    fails = {k: v for k, v in invariants.check(uot_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_uot.py -v`

- [ ] **Step 3: Implement `moire/ideas/uot.py`**

Key mechanics:
1. Extract the 4 WB-normalised sub-planes `(R, G1, G2, B)` on the 2×2 block grid (shift-aligned cleanly for any Bayer phase so `phase_invariance` holds).
2. Run vectorized radius-1 Sinkhorn UOT (`sinkhorn_g12`) to compute the sharp midpoint Wasserstein barycenter `G_mid` between `G1` and `G2`, and transport `R` and `B` to the same block-center coordinate with unbalanced penalty `rho` absorbing chromatic jumps.
3. Form edge-aligned local chromaticity ratios from `(R_aligned, G_mid, B_aligned)`, upsample smoothly to photosites, apply gain-only (with `RATIO_TRUST` weak-channel fallback) and `apply_clip_rule`.
4. Register `Idea("uot", uot_method, home=("colour_edges", "text_on_colour", "neutral_detail"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_uot.py -v
uv run python ladder.py uot t0
uv run python ladder.py uot tune '[{"eps":0.03,"rho":0.2},{"eps":0.06,"rho":0.2},{"eps":0.12,"rho":0.2},{"eps":0.03,"rho":1.0},{"eps":0.06,"rho":1.0},{"eps":0.12,"rho":1.0}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/uot.py experiments/moire/tests/test_idea_uot.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 8_uot radius-1 unbalanced optimal transport"
```

---

### Task 15: Idea `9b_diffraction` — Wavelength-Scaled Diffraction MTF

**Files:**
- Create: [experiments/moire/moire/ideas/diffraction.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/moire/ideas/diffraction.py)
- Test: [experiments/moire/tests/test_idea_diffraction.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/tests/test_idea_diffraction.py)

**Interfaces:**
- Consumes: `moire.diffusion.diffused_products`, `moire.carrier.from_products`, `moire.compose.compose`, `moire.compose.wb_gains`, `moire.compose.apply_clip_rule`.
- Produces: `diffraction_method(cfa: Cfa, k_diff: float = 1.0, grad_t: float = 0.05) -> np.ndarray`, registered as `Idea("diffraction", ...)`.

- [ ] **Step 1: Write failing test (`test_idea_diffraction.py`)**

```python
from __future__ import annotations

from moire import invariants
from moire.ideas.diffraction import diffraction_method


def test_diffraction_invariants():
    fails = {k: v for k, v in invariants.check(diffraction_method).items() if v}
    assert not fails, fails
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_idea_diffraction.py -v`

- [ ] **Step 3: Implement `moire/ideas/diffraction.py`**

Key mechanics:
1. If `cfa.f_number is None` or `cfa.f_number < 4.0`, return `B`'s output unchanged.
2. Otherwise compute differential Gaussian bandwidth-matching sigmas $\sigma_{\Delta G}, \sigma_{\Delta B}$ scaled by `k_diff * f_number / 8.0` so G and B match Red's diffraction MTF *only* for chromaticity estimation (blended on edges above `grad_t`).
3. Estimate diffused ratios `(c1, c2)` on the PSF-matched mosaic, then apply those clean gains back to the **unblurred** raw photosites `cfa.v` + `apply_clip_rule`.
4. Register `Idea("diffraction", diffraction_method, home=("diffraction_f8", "neutral_detail"), bar=_bar, base="rust_pixel_edge")`.

- [ ] **Step 4: Run tests and ladder (`t0` → `tune` → optional 1 revision → `t2`)**

Run:
```bash
uv run pytest tests/test_idea_diffraction.py -v
uv run python ladder.py diffraction t0
uv run python ladder.py diffraction tune '[{"k_diff":0.5,"grad_t":0.02},{"k_diff":1.0,"grad_t":0.02},{"k_diff":1.5,"grad_t":0.02},{"k_diff":0.5,"grad_t":0.08},{"k_diff":1.0,"grad_t":0.08},{"k_diff":1.5,"grad_t":0.08}]'
```

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/ideas/diffraction.py experiments/moire/tests/test_idea_diffraction.py experiments/moire/results/ladder.csv
git commit -m "feat(moire): test 9b_diffraction wavelength-matched chromaticity"
```

---

## Phase 4: Verdicts, Pair Sheets & Report

### Task 16: Update `verdicts.py`, Render Promoted Pair Sheets, Append `REPORT.md`, Full Verification

**Files:**
- Modify: [experiments/moire/verdicts.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/verdicts.py#L14-L16)
- Modify (only if any idea promoted): [experiments/moire/run_real.py](file:///Users/henry/sandbox/gr-mc/experiments/moire/run_real.py)
- Modify: [experiments/moire/REPORT.md](file:///Users/henry/sandbox/gr-mc/experiments/moire/REPORT.md)

- [ ] **Step 1: Update `GATE_OF` in `verdicts.py` so every round-2 ladder idea links to its gate name**

```python
GATE_OF = {
    "spectral": "spectral_tone",
    "hdr_clip": "9a_hdr_clip",
    "diffraction": "9b_diffraction",
    "photon": "1_photon",
    "kspace": "2_kspace",
    "selfboot": "3_selfboot",
    "fisherrao": "4_fisherrao",
    "hankel": "5_hankel",
    "isophote": "6_isophote",
    "mdl": "7_mdl",
    "uot": "8_uot",
}
```

- [ ] **Step 2: Run `uv run python verdicts.py` and verify every round-2 idea appears with its exact verdict**

Run (from `experiments/moire`): `uv run python verdicts.py`

- [ ] **Step 3: If any idea was promoted at T2, implement `sheet_pair` in `run_real.py` and render side-by-side contact sheets**

- [ ] **Step 4: Append `"Nine new paradigms (Dec 10, round 2)"` section to `experiments/moire/REPORT.md`**

Include the verdict table, exact numbers for each killed/parked/promoted paradigm, wall-clock phase timings, caveats, and any design-rule exceptions.

- [ ] **Step 5: Run full test suite (excluding slow `test_selfburst_method.py`) and commit**

Run (from `experiments/moire`): `uv run pytest --ignore=tests/test_selfburst_method.py`
Expected: 100% pass, 0 failures.

```bash
git add experiments/moire/verdicts.py experiments/moire/REPORT.md experiments/moire/results/
git commit -m "docs(moire): report round-2 verdicts for nine new paradigms"
```
