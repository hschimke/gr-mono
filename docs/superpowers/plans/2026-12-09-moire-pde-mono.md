# Moiré and PDE Mono Reconstruction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prototype four full-size mono reconstructions (A carrier demodulation, B diffusion, C variational, D Kalman "de-hum"), score them against pixel-local on a synthetic ground-truth benchmark and on real GR IV crops, and write up what won.

**Architecture:** A Rust example dumps exact decoded CFA data to `.npy` and `.json`. A Python package in `experiments/moire/` holds the shared data model, scenes, metrics and baselines, plus one module per method. Every method has the same signature and estimates merge 4's value at every photosite. A and D estimate the colour carriers, and one shared `compose` turns carriers into mono. B refines carriers, and C refines B's result jointly.

**Tech Stack:** Rust (existing `grmono` crate), Python 3 via `uv` (numpy, scipy, pillow, pytest).

**Spec:** `docs/superpowers/specs/2026-12-09-moire-pde-mono-design.md`

## Global Constraints

- Branch `claude/moire-pattern-analysis-6f2d7c`. The existing modes (`merge4`, `pixel`, `pixel_local`) and their tests are not modified.
- The no-neighbours anti-goal is lifted on this branch only.
- Output units everywhere are **merge 4 units** before the clamp: `m = (wR·R + wG·G + wB·B) / (Σw · m_white)`, with `m_white = (wR·n̂R + wG·n̂G + wB·n̂B)/Σw` and `n̂ = neutral / max(neutral)`. R, G and B are normalised photosite values `(raw − black)/(white − black)`, without white balance.
- Weight presets: none = (1, 1, 1); red = (1.0, 0.1, 0.02).
- No gamma, sharpening or tone curve in any method output. PNGs for viewing get sRGB gamma at write time only.
- Real samples: `/Users/henry/sandbox/gr-mc/samples/R0000486.DNG`, `R0000508.DNG`, `R0000523.DNG`. Dumps go to `experiments/moire/data/` (git-ignored).
- Anti-goal: invented detail. No method is called a win on the grid metric alone.

## Shared model (used by every Python task)

```python
# experiments/moire/moire/cfa.py
@dataclass
class Cfa:
    v: np.ndarray        # (H, W) float64, normalised photosites, may be < 0
    pattern: np.ndarray  # (2, 2) int, 0=R 1=G 2=B, indexed [row%2][col%2]
    neutral: np.ndarray  # (3,) AsShotNeutral R, G, B
    clipped: np.ndarray  # (H, W) bool, raw >= white
    weights: np.ndarray  # (3,)
```

Carrier signs, valid for any Bayer phase:
- `s1 = +1` on R and B sites, `−1` on G sites. This is the (π,π) carrier.
- `s2 = +1` on R, `−1` on B, `0` on G. This is the (π,0)+(0,π) carriers.

With `L = (R+2G+B)/4`, `C1 = (R−2G+B)/4` and `C2 = (R−B)/2`, every photosite obeys `v = L + C1·s1 + C2·s2`. In merge 4 units:

`m = (L + α·C1 + β·C2) / m_white`, where `α = (wR − wG + wB)/Σw` and `β = (wR − wB)/Σw`.

## Review Focus

1. **Clipped highlights.** A block with any clipped site must output merge 4's value on all four sites, flat and with no grid, in every method. Test: `test_clip_rule_all_methods`.
2. **Below-black noise in the shadows.** Negative `v` must pass through. No method may produce NaN or inf. Division by near-zero is forbidden. Test: `test_dark_noise_finite_all_methods`.
3. **A different Bayer phase than RGGB.** Results must match after an equivalent shift. Test: `test_phase_invariance_all_methods`.
4. **Red-filter weights (1, 0.1, 0.02).** A neutral flat field stays flat. Test: `test_red_weights_flat_neutral_all_methods`.
5. **Image borders.** No ring or bias wider than 8 photosites at the frame edge on a flat colour field. Test: `test_flat_colour_borders_all_methods`.

All five live in `tests/test_invariants.py`, are parametrised over `METHODS` (Task 9), and are added in Task 5. Each method task adds its entry to `METHODS`.

---

### Task 1: CFA dump from Rust

**Files:**
- Modify: `crates/grmono/src/lib.rs`: add the hidden `decode_cfa`
- Create: `crates/grmono/examples/dump_cfa.rs`
- Modify: `crates/grmono/tests/convert.rs`: one test
- Modify: `.gitignore`: add `experiments/moire/data/`, `experiments/moire/.venv/`

**Interfaces:**
- Produces: `#[doc(hidden)] pub fn decode_cfa(input: &[u8]) -> Result<CfaImage, Error>`, which returns `decode::decode(input)?.cfa`.
- Produces files for `<stem>` (optional crop `y,x,h,w`, snapped to even y and x):
  - `<stem>_v.npy`: f32 (H, W), normalised.
  - `<stem>_clip.npy`: u8 (H, W).
  - `<stem>_pl.npy`: f32 (H, W), Rust `mono::pixel_local` with default weights, cropped after converting the full frame.
  - `<stem>.json`: `{"pattern": [[0,1],[1,2]], "neutral": [r,g,b], "black": [[..]], "white": w, "crop": [y,x,h,w]}`.
- `.npy` is written by hand: v1.0 header `{'descr': '<f4', 'fortran_order': False, 'shape': (H, W), }`, padded to a multiple of 64 bytes.

- [ ] **Step 1:** Write the test `decode_cfa_matches_synthetic_dimensions` in `tests/convert.rs`. Build a synthetic DNG with the existing `synth` builder, call `grmono::decode_cfa`, and assert that width, height and pattern equal the builder's inputs.
- [ ] **Step 2:** Run `cargo test -p grmono --features synth decode_cfa`. Expected: FAIL, `decode_cfa` not found.
- [ ] **Step 3:** Add `decode_cfa` to `lib.rs`, and write `dump_cfa.rs`: `dump_cfa <in.DNG> <out_dir> [y,x,h,w]`.
- [ ] **Step 4:** Run the test again (PASS). Then run `cargo run --release -p grmono --example dump_cfa -- /Users/henry/sandbox/gr-mc/samples/R0000508.DNG experiments/moire/data 2000,3000,512,512`. Expected: four files, and `_v.npy` is 1,048,704 bytes.
- [ ] **Step 5:** Commit with "Add CFA dump example for the moiré experiment".

### Task 2: Python project, data model and loader

**Files:**
- Create: `experiments/moire/pyproject.toml` (deps: numpy, scipy, pillow, pytest), `experiments/moire/moire/__init__.py`, `moire/cfa.py`, `tests/test_cfa.py`

**Interfaces:**
- Produces: `Cfa` (above).
- Produces: `carriers(pattern, shape) -> tuple[np.ndarray, np.ndarray]` (s1, s2).
- Produces: `m_white(cfa) -> float`.
- Produces: `alpha_beta(weights) -> tuple[float, float]`.
- Produces: `load_dump(dir: Path, stem: str, weights=(1,1,1)) -> Cfa`.
- Produces: `rust_pixel_local(dir, stem) -> np.ndarray`.

- [ ] **Step 1:** Write the tests:
  - `test_carrier_identity`: random R, G, B fields mosaiced by any of the 4 phases satisfy `v == L + C1*s1 + C2*s2` to 1e-12.
  - `test_m_white_matches_rust_formula`: neutral (0.5, 1, 0.7) with w = 1,1,1 gives `m_white == (0.5+1+0.7)/3`.
  - `test_load_dump_roundtrip`: a tiny dump written by numpy loads back exactly.
- [ ] **Step 2:** Run `cd experiments/moire && uv run pytest tests/test_cfa.py`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement `moire/cfa.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit.

### Task 3: Synthetic scenes and the mosaic

**Files:**
- Create: `moire/scenes.py`, `tests/test_scenes.py`

**Interfaces:**
- Consumes: `Cfa`.
- Produces: `Scene = namedtuple('Scene', 'name rgb')`, where `rgb` is (H, W, 3) float64 in normalised camera units.
- Produces: `SCENES: dict[str, Callable[[int], np.ndarray]]` (seed → rgb), 512×512, keys:
  - `zoneplate_colour`: a chirp reaching Nyquist, on a colour ramp.
  - `text_on_colour`: 1–3 px strokes on saturated backgrounds.
  - `colour_edges`: saturated edges at 0°, 7°, 30° and 45°.
  - `red_light`: a tiny saturated light with a 6 px glow on dark.
  - `texture`: band-limited fractal noise in luminance, slow colour.
  - `neutral_detail`: grey zoneplate plus text, no colour.
- Every scene is rendered at 4× and box-downsampled. That models the photosite aperture; the GR has no AA filter.
- Produces: `mosaic(rgb, pattern, neutral, weights, iso_gain: float|None, seed) -> tuple[Cfa, np.ndarray]`, returning (cfa, truth).
  - Truth is the Global Constraints formula applied to the noise-free rgb.
  - Noise is Poisson-Gaussian: `v_noisy = (poisson(v·g) + normal(0, 3))/g`, with g photo-electrons per unit at white. ISO levels used: g = None (no noise), 4000, 400.
  - Sites with `v ≥ 1` are clipped.
- Neutral for scenes: (0.48, 1.0, 0.65), typical daylight.

- [ ] **Step 1:** Write the tests:
  - `test_neutral_scene_truth_flat_mosaic_has_grid_free_truth`: a uniform neutral grey gives truth == grey·const.
  - `test_mosaic_samples_right_channel`: each site equals the rgb channel the pattern names.
  - `test_scenes_shapes_and_range`: every scene is (512, 512, 3) and lies within [0, 1.2].
  - `test_noise_seeded`: same seed gives identical noise.
- [ ] **Step 2:** Run (FAIL). **Step 3:** Implement. **Step 4:** Run (PASS). **Step 5:** Commit.

### Task 4: Metrics

**Files:**
- Create: `moire/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- All metrics skip a 16-photosite border.
- Produces: `psnr(out, truth) -> float`, with peak 1.0.
- Produces: `band_retention(out, truth) -> dict[str, float]`.
  - Radial FFT bands `low` (<0.125 cycles/px), `mid` (0.125–0.25), `high` (0.25–0.4) and `nyq` (0.4–0.5).
  - Value per band: `1 − ‖E_band‖²/‖T_band‖²`, where E = out − truth and T = truth − mean.
  - 1 means the band is perfect; below 0 is worse than flat.
- Produces: `grid(out) -> float`, in percent.
  - Over 32×32-block tiles, compute each 2×2 position's mean deviation from the block mean.
  - Take the RMS over tiles and positions, divided by the global mean, ×100.
  - Usable without truth, so it is the metric for real files.
- Produces: `false_detail(out, truth) -> float`.
  - `hp` = image minus Gaussian blur, σ = 1 photosite.
  - Value: `Σ max(|hp(out)| − |hp(truth)|, 0)² / Σ hp(truth)²`.
  - This is the invented-detail score; lower is better.

- [ ] **Step 1:** Write the tests:
  - `test_psnr_identical_is_inf`.
  - `test_band_retention_perfect_is_one`.
  - `test_band_retention_blur_kills_nyq`: a σ = 2 blur gives `nyq < 0.2` and `low > 0.95`.
  - `test_grid_zero_on_flat_and_large_on_pixel_mode_checkerboard`: a ±10% 2×2 pattern gives ≈ 10.
  - `test_false_detail_zero_for_truth_positive_for_added_noise`.
- [ ] **Step 2–4:** Run (FAIL), implement, run (PASS). **Step 5:** Commit.

### Task 5: Baselines, the shared compose, the clip rule and the invariant tests

**Files:**
- Create: `moire/baselines.py`, `moire/compose.py`, `moire/registry.py`, `tests/test_baselines.py`, `tests/test_invariants.py`

**Interfaces:**
- Every method has the signature `Method = Callable[[Cfa], np.ndarray]`: (H, W) output in merge 4 units, no clamp.
- Produces in `baselines.py`:
  - `merge4_up(cfa)`: merge 4 value repeated on all four sites.
  - `pixel(cfa)`: Rust pixel mode without the clamp.
  - `pixel_local(cfa)`: a port of `mono.rs::pixel_local` with sigma 2 blocks, floor 1/4096 and the clipped-block rule, without the clamp.
  - `bilinear(cfa)`: bilinear demosaic, then the weighted sum in merge 4 units.
- Produces in `compose.py`:
  - `compose(cfa, C1, C2) -> np.ndarray`, which computes `L = v − C1·s1 − C2·s2`, then `m = (L + α·C1 + β·C2)/m_white`.
  - `apply_clip_rule(cfa, out) -> np.ndarray`: blocks with a clipped site get `merge4_up`.
- Produces in `registry.py`: `METHODS: dict[str, Method]`, starting with `merge4_up`, `pixel`, `pixel_local` and `bilinear`.

- [ ] **Step 1:** Write `test_baselines.py`:
  - `test_compose_with_true_carriers_is_exact`: a mosaiced random rgb with its true C1 and C2 gives exactly the truth.
  - `test_pixel_local_matches_rust_dump`: max |Δ| < 1e-4 against `rust_pixel_local` on the R0000508 crop, ignoring a 12-photosite border. Skipped if the dump is missing.
  - `test_pixel_local_flat_saturated_colour_equals_truth`, to 1e-6.
- [ ] **Step 2:** Write `test_invariants.py`, parametrised over `METHODS`, with the five Review Focus tests:
  - `test_clip_rule_all_methods`: on a scene whose upper half is clipped neutral, that half equals merge4_up exactly.
  - `test_dark_noise_finite_all_methods`: v ~ N(0, 0.002) gives an all-finite result with mean |out| < 0.01.
  - `test_phase_invariance_all_methods`: mosaic one rgb with RGGB, then with GRBG after shifting the rgb by one column. Outputs agree to 1e-6 away from the border.
  - `test_red_weights_flat_neutral_all_methods`: a neutral flat field under (1, 0.1, 0.02) has `grid < 0.01`, except `pixel`, which is marked xfail as known.
  - `test_flat_colour_borders_all_methods`: a flat (0.6, 0.3, 0.1) field has |out − truth| < 1e-3 everywhere, including borders.
- [ ] **Step 3:** Run `uv run pytest`. Expected: FAIL.
- [ ] **Step 4:** Implement. All four baselines pass the invariants, apart from the known pixel xfail.
- [ ] **Step 5:** Commit.

### Task 6: A, carrier demodulation

**Files:**
- Create: `moire/carrier.py`, `tests/test_carrier.py`
- Modify: `moire/registry.py`: add `"A_carrier"`

**Interfaces:**
- Consumes: `compose`, `apply_clip_rule`, `carriers`.
- Produces: `estimate_carriers(cfa) -> tuple[C1, C2]`.
- Produces: `carrier_method(cfa) -> np.ndarray`, which is `apply_clip_rule(cfa, compose(cfa, *estimate_carriers(cfa)))`.

Algorithm (the design calls this an adaptive, direction-aware Dubois-style method; the filters are the builder's choice):
- C1 = lowpass(v·s1). The product moves C1 to baseband, and L moves to (π,π).
- C2 has two copies, at (π,0) and (0,π). Build `s2h = +1/−1` on R/B sites from the column parity alone, and `s2v` from the row parity alone.
- Demodulate each copy separately, low-passing each with a filter elongated along its non-modulated axis: C2h = lowpass_h(v·s2h·mask), C2v likewise.
- Blend per site with weights inversely proportional to the local energy of horizontal and vertical luminance detail, so the copy that horizontal stripes alias into loses at horizontal stripes.
- Measure that energy from a first-pass L = v − C1·s1.

- [ ] **Step 1:** Write the tests:
  - `test_flat_colour_exact`.
  - `test_neutral_detail_passes_luminance`: on `neutral_detail` without noise, `band_retention['high'] > 0.95`.
  - `test_beats_pixel_local_on_colour_edges_psnr` is NOT a test; it is a benchmark result. Leave it out.
  - `test_grid_small_on_text_on_colour`: grid < 0.5.
- [ ] **Step 2–4:** Run (FAIL), implement, run (PASS, including the invariants). **Step 5:** Commit.

### Task 7: D, de-humming with a Kalman smoother

**Files:**
- Create: `moire/dehum.py`, `tests/test_dehum.py`
- Modify: `moire/registry.py`: add `"D_dehum"`

**Interfaces:**
- Consumes: `compose`, `apply_clip_rule`, `merge4_up`.
- Produces: `track_rows(v, x_is_X: np.ndarray, q_a, q_d, r, jump_tau, jump_var) -> tuple[d, var_d]`. It runs on every row at once, vectorised over rows and looping over columns.
- Produces: `dehum_carriers(cfa) -> tuple[C1, C2, var]`.
- Produces: `dehum_method(cfa, fallback_var: float = FALLBACK_VAR) -> np.ndarray`.

Algorithm:
- **Per row.** Each row alternates G and X, where X is R or B. The state is `[a, d]` with `v_x = a_x + d_x·σ_x`, σ = +1 on X and −1 on G. So a = (X+G)/2 and d = (X−G)/2.
- **Process model.** Random walk on both. q_a is large, since luminance follows the data; q_d is small, since colour drifts.
- **Observation noise.** r per site, from the Poisson-Gaussian estimate `r = σ_read² + max(v, 0)/g`. Get σ_read and g from a MAD fit on high-pass residuals of the frame.
- **Adaptive jump.** When `innovation²/S > jump_tau` (default 9), add `jump_var` to P_dd before the update. This is the re-lock at colour edges.
- **Smoothing.** Forward Kalman filter, then a backward RTS smoother.
- **Columns.** Run the same on columns via the transpose.
- **Fusion.** At each site, fuse (X−G) estimates by inverse variance:
  - R−G at an R site comes from its row and its column.
  - B−G at an R site comes from the mean of the estimates on rows y±1 and columns x±1 that carry B.
  - Proceed symmetrically for G and B sites.
- **To carriers.** C1 = (ΔRG + ΔBG)/4 and C2 = (ΔRG − ΔBG)/2, where Δ means the full difference (2·d).
- **Confidence fallback.** Where the fused variance exceeds `fallback_var`, blend toward merge4_up with weight `var/(var + fallback_var)`.
- Pick the defaults (q_a, q_d, jump_tau, jump_var, FALLBACK_VAR) on the training scenes; see Task 9.

- [ ] **Step 1:** Write the tests:
  - `test_constant_colour_converges`: a flat colour gives |d − d_true| < 1e-4 away from 8 px of the ends.
  - `test_relocks_within_three_photosites`: a step from (0.6, 0.3, 0.1) to (0.1, 0.3, 0.6) at x = 256 gives |C error| < 5% of the step by x = 259 and before x = 253.
  - `test_variance_high_on_nyquist_luminance`: a grey stripe pattern at Nyquist along rows gives a median var 10× that of a flat field.
  - `test_flat_colour_exact`.
- [ ] **Step 2–4:** Run (FAIL), implement, run (PASS, including the invariants). **Step 5:** Commit.

### Task 8: B (diffusion) and C (variational)

**Files:**
- Create: `moire/diffusion.py`, `moire/variational.py`, `tests/test_diffusion.py`, `tests/test_variational.py`
- Modify: `moire/registry.py`: add `"B_diffusion"`, `"C_variational"`

**Interfaces:**
- Produces: `diffuse_carriers(cfa, C1_0, C2_0, guide, iters=50, kappa=None, outer=3) -> tuple[C1, C2]`.
- Produces: `diffusion_method(cfa, seed: str = "A") -> np.ndarray`, where seed ∈ {"A", "D"} names which method's carriers start it.
- Produces: `variational_method(cfa, lam_tv=..., mu_c=..., iters=300) -> np.ndarray`, initialised from `diffusion_method`.

B algorithm:
- Start from the unfiltered demodulated products (v·s1 for C1, and the direction-blended v·s2 for C2), not A's low-passed ones. Diffusion is the low-pass.
- Use Perona–Malik on the C fields, explicit scheme, dt = 0.2. Conductance is `g = 1/(1 + (|∇m̂|² + |∇Ĉ|²)/κ²)`, with m̂ from `compose` on the current carriers.
- Seed the first conductance from A's or D's mono output. κ defaults to 2× the median gradient magnitude.
- Run `outer` rounds of (diffuse `iters` steps, recompose m̂, recompute g).

C algorithm:
- Unknowns are m, C1 and C2. The data model is `v = m·m_white − C1·(α − s1) − C2·(β − s2)`.
- Energy: `½Σ(v − model)²/r + lam_tv·TV_huber(m, ε=1e-3) + mu_c·TV_huber(C1, C2, ε=1e-2)`. The C terms are TV, not quadratic, so colour can jump at edges.
- Solve with Chambolle–Pock primal-dual for `iters` iterations.
- r is the per-site noise variance from Task 7's estimator.

- [ ] **Step 1:** Write the tests:
  - `test_B_flat_colour_exact`.
  - `test_B_preserves_colour_step`: carrier error at 3 px from a step is below A's at the same place.
  - `test_C_energy_decreases_monotonically`: logged per 10 iterations.
  - `test_C_flat_colour_exact`.
  - `test_C_no_false_detail_on_smooth_ramp`: `false_detail < 1e-3`.
- [ ] **Step 2–4:** Run (FAIL), implement, run (PASS, including the invariants). **Step 5:** Commit.

### Task 9: Benchmark, real files and report

**Files:**
- Create: `experiments/moire/run_bench.py`, `run_real.py`, `experiments/moire/REPORT.md`, and `experiments/moire/results/` (CSV plus small PNG crops, committed).

**Interfaces:**
- Consumes: `METHODS`, `SCENES`, `mosaic`, every metric, `load_dump`.
- **Tuning split.** Tune B, C and D on seeds 0–1 of every scene. Report on seeds 2–4. Never tune on the reporting seeds.
- **`run_bench.py`** writes `results/bench.csv` with the columns scene, iso, method, psnr, band_low, band_mid, band_high, band_nyq, grid, false_detail, seconds.
- **`run_real.py`** dumps three crops per sample (`dump_cfa` with crops chosen by the implementer, near a coloured light, fine text and foliage) and writes:
  - `results/real.csv`: grid per method.
  - `results/<stem>_<crop>_<method>.png`: 2× nearest-neighbour upscale, sRGB gamma, same exposure across methods.
  - `results/<stem>_<crop>_sheet.png`: a contact sheet.

- [ ] **Step 1:** Run `uv run python run_bench.py`. Expected: the CSV covers 6 scenes × 3 ISO levels × 8 methods with no NaN.
- [ ] **Step 2:** Run `uv run python run_real.py`. Expected: 9 contact sheets.
- [ ] **Step 3:** Write `REPORT.md`:
  - A results table: mean per method over the reporting seeds, and per scene where it changes the story.
  - What each rung added.
  - Where each method fails, with crops.
  - A false-detail verdict.
  - A recommendation of which method, if any, to port to Rust.
- [ ] **Step 4:** Run `uv run pytest` and confirm everything passes.
- [ ] **Step 5:** Commit with "Moiré/PDE experiment: benchmark, real-file results and report".
