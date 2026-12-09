# The Image as Its Own Burst Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single-frame mono method `S_selfburst` that finds repeated patches in one Bayer frame, aligns them to a fraction of a photosite, fuses their differently-filtered samples into measured R, G, B per photosite, and falls back to B where coverage is low; benchmarked against frozen B on new repetitive and adversarial scenes.

**Architecture:** A new package `moire/selfburst/` in the existing `experiments/moire` harness: `match.py` (patch search on a guide image), `fuse.py` (kernel-regression fusion and coverage), `method.py` (two-pass pipeline, fallback, clip rule). New scenes go into `moire/scenes.py`; tuning, benchmark and real-crop scripts gain the new method and the constrained objective.

**Tech Stack:** Python 3 with uv, numpy, scipy, pytest (as already used in `experiments/moire`).

**Spec:** `docs/superpowers/specs/2026-12-09-self-burst-mono-design.md`

## Global Constraints

- One DNG frame only, through the existing `dump_cfa` path; no other input.
- B (`B_diffusion`) is frozen at its current tuning (ITERS 5, KAPPA_MULT 0.25, OUTER 1 via `params.apply_tuned()`); every comparison is against it.
- Targets: ≥ 1 dB mean PSNR over B on the four repetitive scenes; mean PSNR within 0.2 dB of B on the old six; false detail per scene (mean over seeds and noise) ≤ max(1.1 × B, B + 0.01); all five invariants pass.
- Adversarial scenes (`near_repeat`, `hue_repeat`) are never in the tuning set.
- Tuning on seeds 0–1 on full 512² scenes, at most three tuned knobs, about 12–20 settings, about an hour of wall time; benchmark on seeds 2–4 at noise None/4000/400.
- Clip rule and mono weights unchanged: output = `apply_clip_rule(cfa, mono)` with the existing `w·RGB` merge.
- Stopping rule: if targets are missed, one more round (diagnose, one change, re-tune, re-run), then the report regardless.
- Python prototype only; minutes per 512² is acceptable.

## Review Focus

1. **Flat or noise-only regions** — every patch "matches" every other; fusion must not turn noise into repeated texture (cloning grain). Expected: output ≈ B, false detail ≤ B. Test in Task 4.
2. **Clipped photosites** — clipped samples in a matched patch must not be fused as data. Expected: a copy with a clipped region contributes nothing there. Test in Task 3.
3. **Dark patches / zero gain** — the per-match brightness gain must not divide by ~0 or blow up dim copies. Expected: finite output, low weight. Test in Task 2.
4. **Frame borders** — search windows and patches that run off the frame. Expected: no index errors, borders fall back to B; covered by the existing border invariant plus Task 2's edge test.
5. **Noise level** — match acceptance must scale with the noise model, so heavy-noise frames don't accept everything or reject everything. Expected: on gain 400, coverage on a periodic scene stays high and on a non-repeating scene stays low. Test in Task 4.

---

### Task 1: Repetitive and adversarial scenes

**Files:**
- Modify: `experiments/moire/moire/scenes.py`
- Test: `experiments/moire/tests/test_scenes_repeat.py`

**Interfaces:**
- Consumes: `_down`, `_grid`, `_cam`, `_hue`, `_text_layer` already in `scenes.py`.
- Produces: scene functions `bricks, text_page, weave, facade, near_repeat, hue_repeat` (each `(seed: int) -> np.ndarray` of shape (512, 512, 3), camera units, like the existing scenes), added to `SCENES`; tuples `OLD_SCENES` (the existing six names), `REPEAT_SCENES = ("bricks", "text_page", "weave", "facade")`, `ADVERSARIAL_SCENES = ("near_repeat", "hue_repeat")`, `TUNE_SCENES = OLD_SCENES + REPEAT_SCENES`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from moire.scenes import SCENES, OLD_SCENES, REPEAT_SCENES, ADVERSARIAL_SCENES, TUNE_SCENES

def test_scene_lists():
    assert set(SCENES) == set(OLD_SCENES + REPEAT_SCENES + ADVERSARIAL_SCENES)
    assert not set(TUNE_SCENES) & set(ADVERSARIAL_SCENES)

def test_new_scenes_shape_range_and_seed():
    for name in REPEAT_SCENES + ADVERSARIAL_SCENES:
        a, b = SCENES[name](0), SCENES[name](1)
        assert a.shape == (512, 512, 3) and np.isfinite(a).all() and a.min() >= 0
        assert not np.allclose(a, b)

def test_bricks_period_is_odd_in_photosites():
    # Horizontal autocorrelation of luminance peaks at a period p with p % 2 == 1 (or non-integer).
    lum = SCENES["bricks"](0).sum(-1)[200:300]
    ac = [np.mean(lum[:, :-d] * lum[:, d:]) for d in range(8, 80)]
    p = 8 + int(np.argmax(ac))
    assert p % 2 == 1

def test_hue_repeat_same_luminance_different_hue():
    rgb = SCENES["hue_repeat"](0)
    left, right = rgb[:, :256], rgb[:, 256:]
    assert np.abs(left.sum(-1) - right.sum(-1)).mean() < 0.02 * left.sum(-1).mean()
    assert np.abs(left / left.sum(-1, keepdims=True) - right / right.sum(-1, keepdims=True)).mean() > 0.05
```

- [ ] **Step 2: Run** `cd experiments/moire && uv run -q pytest -q tests/test_scenes_repeat.py` — Expected: FAIL (ImportError on `OLD_SCENES`).

- [ ] **Step 3: Implement the six scenes and the tuples in `moire/scenes.py`**

All rendered at 4× and box-downsampled with `_down` (as the existing scenes), converted with `_cam`. Seed varies phase, colours and per-element jitter. Contents per spec: `bricks` (coloured bricks, mortar, per-brick shade jitter ±10%, brick period an odd number of photosites, e.g. 23 × 11); `text_page` (glyphs from `_text_layer` repeated on a tinted page, a third of them coloured); `weave` (two-colour periodic weave with a period near 3 photosites); `facade` (window grid with frames and coloured blinds, period drifting ~1% per window across the frame); `near_repeat` (alike glyphs differing in one stroke, plus a texture with random per-cell variation); `hue_repeat` (one luminance pattern, left half one hue, right half another, same luminance).

- [ ] **Step 4: Run** the new tests and the full suite: `uv run -q pytest -q` — Expected: all pass (existing tests unaffected; `test_scenes.py` may iterate SCENES and must still pass).

- [ ] **Step 5: Commit** — `git add moire/scenes.py tests/test_scenes_repeat.py && git commit -m "Self-burst: repetitive and adversarial scenes"`

---

### Task 2: Patch matching

**Files:**
- Create: `experiments/moire/moire/selfburst/__init__.py`, `experiments/moire/moire/selfburst/match.py`
- Test: `experiments/moire/tests/test_selfburst_match.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (works on any 2D float guide).
- Produces:
  - `@dataclass class Matches: ref_y: np.ndarray (int, N); ref_x: np.ndarray (int, N); dy: np.ndarray (float, N, K); dx: np.ndarray (float, N, K); gain: np.ndarray (float, N, K); cost: np.ndarray (float, N, K)` — for reference patch n at top-left (ref_y[n], ref_x[n]), its k-th match is at (ref_y+dy, ref_x+dx) with brightness `gain` (copy ≈ gain × reference) and noise-normalised cost (≈ 1 for a match differing only by noise).
  - `find_matches(guide: np.ndarray, noise_var: np.ndarray, patch: int = PATCH, stride: int = STRIDE, search: int = SEARCH, k: int = K) -> Matches`
  - Module globals `PATCH = 8`, `STRIDE = 4`, `SEARCH = 32`, `K = 8` (read at call time via `None` defaults, as in `test_tunable.py`, so tuning works).
  - The zero offset is excluded; `gain` is clamped to [0.25, 4]; patches whose mean guide value is below the noise floor get `cost = inf`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from moire.selfburst.match import find_matches

def _periodic(p=7.0, n=128):
    y, x = np.mgrid[:n, :n]
    return 0.5 + 0.3 * np.sin(2 * np.pi * x / p) * np.cos(2 * np.pi * y / 13.0)

def test_finds_odd_period_with_subpixel_accuracy():
    g = _periodic(7.0); m = find_matches(g, np.full(g.shape, 1e-6))
    i = len(m.ref_y) // 2
    assert np.any((np.abs(np.abs(m.dx[i]) - 7.0) < 0.1) & (np.abs(m.dy[i]) < 0.1))

def test_fractional_shift_recovered():
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter, shift
    tex = gaussian_filter(rng.random((96, 96)), 1.5)
    g = np.concatenate([tex, shift(tex, (0, 2.5), order=3, mode="wrap")], axis=1)
    m = find_matches(g, np.full(g.shape, 1e-6), search=100)
    i = np.where((m.ref_y == 40) & (m.ref_x == 40))[0][0]
    b = np.argmin(m.cost[i])
    assert abs(m.dx[i, b] - (96 + 2.5)) < 0.15 and abs(m.dy[i, b]) < 0.15

def test_no_repetition_costs_high():
    g = np.random.default_rng(1).random((96, 96))
    m = find_matches(g, np.full(g.shape, 1e-4))
    assert np.median(m.cost.min(axis=1)) > 10

def test_dark_patches_and_borders_are_finite():
    g = np.zeros((64, 64)); g[:, 32:] = _periodic(7.0, 64)[:, 32:]
    m = find_matches(g, np.full(g.shape, 1e-6))
    assert np.all(np.isfinite(m.gain)) and np.all((m.gain >= 0.25) & (m.gain <= 4))
    assert np.all(m.ref_y + 8 <= 64) and np.all(m.ref_x + 8 <= 64)
```

- [ ] **Step 2: Run** `uv run -q pytest -q tests/test_selfburst_match.py` — Expected: FAIL (module missing).

- [ ] **Step 3: Implement `find_matches`**

Brute-force integer search over the window (vectorise per offset over all reference patches with box-filtered SSD via `scipy.ndimage.uniform_filter`), cost = SSD after the least-squares gain, divided by `patch² × mean noise_var` over the patch. Keep the K lowest-cost integer offsets (not the zero offset, not offsets that leave the frame). Refine each to sub-photosite by a separable parabolic fit of the cost surface over the 3×3 integer neighbourhood, then one Lucas–Kanade step on the guide.

- [ ] **Step 4: Run** the tests — Expected: PASS.

- [ ] **Step 5: Commit** — `git add moire/selfburst tests/test_selfburst_match.py && git commit -m "Self-burst: sub-photosite patch matching"`

---

### Task 3: Fusion and coverage

**Files:**
- Create: `experiments/moire/moire/selfburst/fuse.py`
- Test: `experiments/moire/tests/test_selfburst_fuse.py`

**Interfaces:**
- Consumes: `Matches` from Task 2; `Cfa` (`v`, `pattern`, `clipped`, `neutral`, `weights`), `colour_map` from `moire/cfa.py`; `wb_domain` from `moire/carrier.py`.
- Produces:
  - `fuse(cfa: Cfa, m: Matches, guide: np.ndarray, noise_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]` returning `rgb` (H, W, 3) in the white-balanced domain and `coverage` (H, W) in [0, 1].
  - Globals: `KERNEL_SIGMA = 0.5` (photosites), `MATCH_SCALE = 3.0` (match weight = exp(−cost / MATCH_SCALE)), `COVER_HALF = 1.0` (effective weight per channel at which coverage is 0.5). Read at call time.
  - Coverage per site = the smallest, over R, G, B, of `1 − exp(−W_c / COVER_HALF)` where `W_c` is the accumulated kernel × match weight of channel c samples **that come from a copy at a different filter colour than the reference site's own colour** plus the site's own sample; even-offset copies add to the value but not to coverage of a channel the site doesn't see.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from moire.scenes import mosaic, NEUTRAL
from moire.selfburst.fuse import fuse
from moire.selfburst.match import find_matches
from moire.carrier import wb_domain

RGGB = np.array([[0, 1], [1, 2]]); W1 = np.ones(3)

def _periodic_rgb(px=7, py=9, n=128):
    y, x = np.mgrid[:n, :n]
    base = 0.4 + 0.25 * np.sin(2 * np.pi * x / px) * np.sin(2 * np.pi * y / py)
    return np.stack([base * 0.9, base * 0.5, base * 0.3 + 0.1 * np.cos(2 * np.pi * x / px)], -1) * NEUTRAL

def _run(rgb, clip=None):
    cfa, _ = mosaic(rgb, RGGB, NEUTRAL, W1, None, 0)
    if clip is not None:
        cfa.clipped[clip] = True
    u = wb_domain(cfa); nv = np.full(u.shape, 1e-6)
    return cfa, fuse(cfa, find_matches(u, nv), u, nv)

def test_odd_period_reconstructs_rgb():
    rgb = _periodic_rgb(); cfa, (out, cov) = _run(rgb)
    truth = rgb / NEUTRAL
    assert np.median(cov[16:-16, 16:-16]) > 0.8
    assert np.abs(out - truth)[16:-16, 16:-16].mean() < 0.01

def test_even_period_gives_no_colour_coverage():
    rgb = _periodic_rgb(px=8, py=10); _, (_, cov) = _run(rgb)
    assert np.median(cov[16:-16, 16:-16]) < 0.2

def test_own_sample_reproduced_when_copies_agree():
    rgb = _periodic_rgb(); cfa, (out, _) = _run(rgb)
    from moire.cfa import colour_map
    cm = colour_map(cfa.pattern, cfa.v.shape); u = wb_domain(cfa)
    own = np.take_along_axis(out, cm[..., None], -1)[..., 0]
    assert np.abs(own - u)[16:-16, 16:-16].max() < 0.02

def test_hue_repeat_not_fused_across_hues():
    from moire.scenes import SCENES
    rgb = SCENES["hue_repeat"](0)[:128, 192:320]   # straddles the hue boundary at column 64
    cfa, (out, _) = _run(rgb)
    truth = rgb / NEUTRAL
    hue = lambda a: a / a.sum(-1, keepdims=True)
    assert np.abs(hue(out) - hue(truth))[16:-16, 16:48].mean() < 0.02
    assert np.abs(hue(out) - hue(truth))[16:-16, 80:-16].mean() < 0.02

def test_clipped_copies_contribute_nothing():
    rgb = _periodic_rgb(); clip = np.zeros((128, 128), bool); clip[:, :40] = True
    _, (a, _) = _run(rgb); _, (b, _) = _run(rgb, clip)
    assert np.abs(a - b)[16:-16, 70:-16].mean() < 0.01  # far from the clipped strip, nothing changes
```

- [ ] **Step 2: Run** `uv run -q pytest -q tests/test_selfburst_fuse.py` — Expected: FAIL.

- [ ] **Step 3: Implement `fuse`**

For every reference patch and each of its K matches, map each photosite (y, x) of the copy (with its colour from `colour_map`, value from `wb_domain(cfa) / gain`) to the reference position (y − dy, x − dx). Splat into per-channel accumulators `num_c`, `den_c` with a Gaussian kernel of `KERNEL_SIGMA` over the 2×2 nearest output sites, weight = match weight × robustness, where robustness = exp(−(sample − guide-predicted value at that site)² / (8 × noise_var)) with the guide-predicted value from the current guide's ratio estimate. Skip clipped photosites. Add each site's own sample at weight 1 to its own channel. `rgb_c = num_c / den_c` where `den_c > 0`, otherwise the guide's channel estimate (B's carriers composed to RGB). Overlapping patches accumulate into the same buffers.

- [ ] **Step 4: Run** the tests — Expected: PASS.

- [ ] **Step 5: Commit** — `git add moire/selfburst/fuse.py tests/test_selfburst_fuse.py && git commit -m "Self-burst: kernel-regression fusion and coverage"`

---

### Task 4: The method, fallback and registration

**Files:**
- Create: `experiments/moire/moire/selfburst/method.py`
- Modify: `experiments/moire/moire/registry.py` (add `"S_selfburst": selfburst_method`)
- Test: `experiments/moire/tests/test_selfburst_method.py`

**Interfaces:**
- Consumes: `find_matches`, `fuse` (Tasks 2–3); `diffusion_method`, `diffuse_carriers` (`moire/diffusion.py`); `site_variance` (`moire/noise.py`); `apply_clip_rule`, `compose`, `wb_gains` (`moire/compose.py`).
- Produces:
  - `selfburst_maps(cfa: Cfa) -> dict[str, np.ndarray]` with keys `"mono"` (H, W), `"coverage"` (H, W), `"copies"` (H, W: number of accepted matches covering each site).
  - `selfburst_method(cfa: Cfa) -> np.ndarray` = `selfburst_maps(cfa)["mono"]`.
  - Global `PASSES = 2`.

Pipeline: guide₀ = B's white-balanced estimate (B carriers composed); noise_var from `site_variance`; pass 1 match + fuse; guide₁ = fused mono where coverage > 0.5, else guide₀; pass 2 match + fuse on guide₁; mono_fused = mono weights applied to the fused RGB (back to camera domain); mono = coverage × mono_fused + (1 − coverage) × B; `apply_clip_rule`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
from params import apply_tuned
from moire.diffusion import diffusion_method
from moire.metrics import psnr, false_detail
from moire.scenes import SCENES, mosaic, NEUTRAL
from moire.selfburst.method import selfburst_maps, selfburst_method

apply_tuned()
RGGB = np.array([[0, 1], [1, 2]]); W1 = np.ones(3)

def test_flat_colour_exact():
    cfa, t = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, W1, None, 0)
    np.testing.assert_allclose(selfburst_method(cfa), t, atol=1e-5)

def test_non_repeating_is_b():
    cfa, _ = mosaic(SCENES["texture"](0)[:128, :128], RGGB, NEUTRAL, W1, 4000, 0)
    m = selfburst_maps(cfa)
    assert m["coverage"][16:-16, 16:-16].mean() < 0.2
    assert np.abs(m["mono"] - diffusion_method(cfa))[16:-16, 16:-16].mean() < 2e-3

def test_flat_noise_is_not_cloned():
    cfa, t = mosaic(np.full((128, 128, 3), 0.2) * NEUTRAL, RGGB, NEUTRAL, W1, 400, 0)
    assert false_detail(selfburst_method(cfa), t) <= max(1.1 * false_detail(diffusion_method(cfa), t),
                                                          false_detail(diffusion_method(cfa), t) + 0.01)

def test_bricks_beat_b_clean_and_noisy():
    for iso in (None, 400):
        cfa, t = mosaic(SCENES["bricks"](0)[:192, :192], RGGB, NEUTRAL, W1, iso, 0)
        m = selfburst_maps(cfa)
        assert m["coverage"][16:-16, 16:-16].mean() > 0.5
        assert psnr(m["mono"], t) > psnr(diffusion_method(cfa), t)
```

- [ ] **Step 2: Run** `uv run -q pytest -q tests/test_selfburst_method.py` — Expected: FAIL.

- [ ] **Step 3: Implement `selfburst_maps`, `selfburst_method`; register `S_selfburst` in `moire/registry.py`.**

- [ ] **Step 4: Run the full suite** `uv run -q pytest -q` — Expected: all pass, including the five invariants in `tests/test_invariants.py`, which now cover `S_selfburst` automatically. If one of them is slow, mark nothing; reduce scene size inside the new test only.

- [ ] **Step 5: Commit** — `git add moire/selfburst/method.py moire/registry.py tests/test_selfburst_method.py && git commit -m "Self-burst: two-pass method with B fallback"`

---

### Task 5: Constrained tuning

**Files:**
- Modify: `experiments/moire/tune.py`, `experiments/moire/params.py`
- Test: `experiments/moire/tests/test_constrained.py`

**Interfaces:**
- Consumes: `TUNE_SCENES` (Task 1); `selfburst` modules (Tasks 2–4).
- Produces:
  - `admissible(fd: dict[str, float], fd_b: dict[str, float]) -> bool` in `params.py`: True iff for every scene `fd[s] <= max(1.1 * fd_b[s], fd_b[s] + 0.01)`.
  - `tune.py S`: cases from `TUNE_SCENES`, seeds 0–1, full 512², noise None/4000/400, run in parallel (`Pool(10)`); computes B's per-scene false detail once; sweeps `MATCH_SCALE ∈ {1.5, 3, 6}`, `COVER_HALF ∈ {0.5, 1, 2}`, `K ∈ {4, 8}` (18 settings); writes rows labelled `S_selfburst` to `results/tuning.csv` with an extra column `admissible` (0/1).
  - `params.apply_tuned()` for `S_selfburst` picks the best-PSNR row **among admissible rows**; if none is admissible, it picks the row with the lowest worst-scene false-detail ratio and prints a warning. Other methods keep "best PSNR ever".

- [ ] **Step 1: Write the failing tests**

```python
from params import admissible

def test_admissible_floor_and_ratio():
    b = {"a": 0.005, "b": 6.0}
    assert admissible({"a": 0.014, "b": 6.5}, b)        # floor +0.01 applies to a; 6.5 <= 6.6
    assert not admissible({"a": 0.016, "b": 6.0}, b)    # a over the floor
    assert not admissible({"a": 0.005, "b": 6.7}, b)    # b over 1.1x
```

- [ ] **Step 2: Run** `uv run -q pytest -q tests/test_constrained.py` — Expected: FAIL (ImportError).

- [ ] **Step 3: Implement `admissible`, the selection rule in `apply_tuned`, and the `S` sweep in `tune.py`.** Existing rows in `tuning.csv` have no `admissible` column; read it as missing and leave old methods' selection unchanged.

- [ ] **Step 4: Run** the full suite — Expected: PASS. Then run the tuning: `PYTHONPATH=. uv run -q python tune.py S > /private/tmp/claude-501/s/091795157439/tune_s.log 2>&1` (background; about an hour). Expected: a `BEST S_selfburst` line; record whether any row was admissible.

- [ ] **Step 5: Commit** — `git add tune.py params.py tests/test_constrained.py results/tuning.csv && git commit -m "Self-burst: constrained tuning against frozen B"`

---

### Task 6: Benchmark, real crops, target check

**Files:**
- Modify: `experiments/moire/run_real.py` (add coverage and copies tiles for `S_selfburst`)
- Create: `experiments/moire/summarise.py`
- Test: none new (the scripts are exercised by running them).

**Interfaces:**
- Consumes: `selfburst_maps` (Task 4); `OLD_SCENES`, `REPEAT_SCENES`, `ADVERSARIAL_SCENES` (Task 1); `admissible` (Task 5); `results/bench.csv` columns as written by `run_bench.py`.
- Produces: `summarise.py` printing, for each method, mean PSNR on old six / repetitive four / adversarial two, per-scene false detail, and a TARGETS block for `S_selfburst` vs `B_diffusion` with PASS/FAIL per target (≥ +1 dB repetitive, ≥ −0.2 dB old six, `admissible` over all ten benchmark scenes + the two adversarial).

- [ ] **Step 1:** Run the benchmark (new scenes are picked up from `SCENES`): `PYTHONPATH=. uv run -q python run_bench.py > /private/tmp/claude-501/s/091795157439/bench_s.log 2>&1` (background). Do not pipe into `head`. Expected: `results/bench.csv` row count = 12 scenes × 3 seeds × 3 noise × number of methods.
- [ ] **Step 2:** Write `summarise.py`; run `PYTHONPATH=. uv run -q python summarise.py`. Expected: the TARGETS block.
- [ ] **Step 3:** Add coverage and copies tiles (scaled 0–1 and 0–2K) to `run_real.py`'s sheets after the `S_selfburst` tile; run `PYTHONPATH=. uv run -q python run_real.py`. Expected: nine sheets regenerated; look at all nine for seams, cloning and blocks.
- [ ] **Step 4: Commit** — `git add run_real.py summarise.py results && git commit -m "Self-burst: benchmark and real crops"`

---

### Task 7: One more round (only if a target failed)

Skip this task entirely if every target in Task 6 passed.

- [ ] **Step 1: Diagnose.** Using `selfburst_maps` on the failing scenes, find which stage fails: matches wrong (check `dx, dy` against the known period on `bricks`/`weave`), fusion wrong at high coverage (error vs coverage scatter), or coverage too strict/lax (error of B vs fused where coverage crosses 0.5). Write the finding as one paragraph in the ledger.
- [ ] **Step 2: Write one failing test** that pins the diagnosed fault on a small synthetic case, in the test file of the module that owns it.
- [ ] **Step 3: Make one change** to fix it; run the full suite. Expected: PASS.
- [ ] **Step 4:** Re-run `tune.py S`, `run_bench.py S_selfburst`, `summarise.py`, `run_real.py S_selfburst`. Record the new TARGETS block.
- [ ] **Step 5: Commit** — `git commit -am "Self-burst: round two — <the change>"`. No further rounds.

---

### Task 8: Report

**Files:**
- Modify: `experiments/moire/REPORT.md` (new section "The image as its own burst (S)", tables updated, verdict bullet, reproduce commands)

- [ ] **Step 1:** Add S's rows to the mean, per-scene PSNR and false-detail tables; add a table for the repetitive and adversarial scenes (B, bilinear, pixel_local, C, S); state each target as met or missed with numbers from `summarise.py`; describe what the coverage maps show on real crops; state whether round two ran and what it changed.
- [ ] **Step 2:** Check every number in the new text against `results/bench.csv` / `summarise.py` output.
- [ ] **Step 3: Commit** — `git add REPORT.md && git commit -m "Report: the image as its own burst"`
