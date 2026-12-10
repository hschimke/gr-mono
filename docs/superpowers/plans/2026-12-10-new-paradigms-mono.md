# New Paradigms for Full-Size Mono Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give a fast, time-budgeted verdict (promoted, parked or killed) on five ideas for full-size mono: lens CA (3), spectral inversion (4), light-source-aware gains (5), grain not grid (7+8), and paint-by-numbers (11).

**Architecture:**
- First, an evaluation harness. It caches every mosaic and baseline, uses the current Rust modes as baselines, and enforces wall-clock limits on a ladder of checks: gate, T0, T1, T2.
- Next, cheap gates measure each idea's premise on real files or the sensor model, before any method is written.
- A spectral scene renderer is built only if an idea that needs it survives its gate.
- Each surviving idea is a module under `moire/ideas/`, judged by the ladder.

**Tech Stack:** Python 3.11+ with numpy, scipy and pillow (via `uv`, in `experiments/moire/`), plus two Rust examples in `crates/grmono/examples/`.

**Spec:** `docs/superpowers/specs/2026-12-10-new-paradigms-mono-design.md`

Work on a branch, `claude/new-paradigms`, not on `main`. Every command
below runs from `experiments/moire/` unless it starts with `cargo`, which
runs from the repo root.

## Global Constraints

- Tier budgets, enforced by the harness, with an overrun recorded as a failure:
  - gate ≤ 2 min;
  - T0 ≤ 10 s;
  - T1 ≤ 60 s;
  - T2 ≤ 5 min, run in the background.
- Method cost: ≤ 1 s for a 256² crop, single-threaded Python.
- T1 uses training seed 0, at 128², with noise `None` and gain 400. T2 uses seeds 2–4, at 256², with noise `None`, 4000 and 400. Nothing tunes on seeds 2–4.
- Sentinel set: `zoneplate_colour`, `colour_edges`, `red_light`.
- Admissible false detail on every scene: `fd ≤ max(1.1 × fd_B, fd_B + 0.01)`.
- Tuning: ≤ 2 parameters and ≤ 12 evaluations per idea, all at T1. Successive halving: 6 settings on the home scenes, the best 2 on full T1. One extension of ≤ 4 settings if the best sits on an edge.
- Kill rules: at most one revision after a T1 miss. A second miss parks the idea.
- Anything expected to take over 2 minutes runs in the background (Bash `run_in_background`). The session moves to the next task meanwhile.
- Contact sheets are made for promoted ideas only.
- No downloaded datasets. Spectra, lights and sensor curves are synthetic.
- Outputs are in merge-4 units before the clamp, as every existing method's are. A Rust mode's output is compared as `min(python, 1)`.
- Generated data goes in `experiments/moire/data/` (already gitignored) and `experiments/moire/cache/` (to be gitignored).
- Whole-experiment target: about 3 hours. If Phase A (the harness) takes more than an hour, stop and simplify it.

## Review Focus

These five failure modes are implied by the spec but not exercised by any
task's main tests. Each has a pinned test in the task that owns it.

1. **A stale cache after a shared module changes.** Editing `moire/cfa.py` or `moire/diffusion.py` must invalidate cached B outputs, not only edits to the baseline's own file. (Task 3: `test_cache_key_covers_package`)
2. **A budget overrun leaves a worker running or writes a half row.** A timed-out run must leave no live child process and must write exactly one `fail` row. (Task 5: `test_budget_timeout_kills_and_records`)
3. **An idea on a frame where its effect is absent.** With no lamps, no measurable CA, or one palette colour, the idea must return its base method's output exactly. (Tasks 11, 14, 16: `test_*_no_effect_returns_base`)
4. **Non-deterministic grain.** The same input must give byte-identical output, and different inputs different grain. (Task 13: `test_mono_noise_deterministic`)
5. **Partly clipped glow.** A lamp's colour must not be estimated from blocks where one channel clipped. Those carry the wrong colour. (Task 11: `test_lamp_chroma_skips_clipped_blocks`)

---

## Phase A: Harness

### Task 1: Real-data dumps

**Files:**
- Modify: `crates/grmono/examples/dump_cfa.rs`
- Create: `experiments/moire/dump_real.py`
- Test: `experiments/moire/tests/test_dumps.py`

**Interfaces:**
- Produces:
  - `dump_cfa <in.DNG> <out_dir> --blocks` writes `<stem>_blocks.npy` (f16, shape `(5, H/2, W/2)`: the 4 positions' normalised values in pattern order, then a clipped-block flag of 0 or 1) and `<stem>.json` (as now). It skips `_pl`/`_pe`.
  - `data/blocks/<stem>_blocks.npy` for the 30 GR IV samples in `../../samples/*.DNG`.
  - `data/crops/<stem>_<name>/` for the nine crops in `run_real.CROPS` at 384² (the existing dump format, including `_pl` and `_pe`).
  - `moire.cfa.load_blocks(path) -> tuple[np.ndarray, np.ndarray, dict]`, returning `(planes (4,by,bx) float32, clipped (by,bx) bool, meta)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dumps.py
BLOCKS = sorted((DATA / "blocks").glob("*_blocks.npy"))

@pytest.mark.skipif(not BLOCKS, reason="run dump_real.py first")
def test_blocks_match_full_dump():
    planes, clipped, meta = load_blocks(DATA / "blocks" / "R0000508_blocks.npy")
    crop = load_dump(DATA / "crops" / "R0000508_plate", "R0000508")
    y, x, h, w = json.loads((DATA / "crops/R0000508_plate/R0000508.json").read_text())["crop"]
    vb = crop.v.reshape(h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2).reshape(4, h // 2, w // 2)
    np.testing.assert_allclose(planes[:, y // 2:(y + h) // 2, x // 2:(x + w) // 2], vb, atol=2e-3)  # f16

def test_all_samples_dumped():
    assert len(BLOCKS) == 30
```

- [ ] **Step 2: Run it and check it fails**

Run: `uv run pytest tests/test_dumps.py -v`
Expected: FAIL with `ImportError: load_blocks`. The first test is skipped.

- [ ] **Step 3: Add `--blocks` to `dump_cfa.rs`**

Parse the flag from any argument position. Write the five planes as
`<f2` using `half::f16` if it is already a dependency, or by a manual f32→f16
conversion otherwise. Don't add a crate for this.

- [ ] **Step 4: Write `dump_real.py`**

Run `cargo build --release -p grmono --example dump_cfa` once, then the
binary once per sample (`--blocks`, into `data/blocks/`) and once per crop
in `run_real.CROPS` (`y,x,384,384`, into `data/crops/<stem>_<name>/`).
Skip outputs that already exist. Add `load_blocks` to `moire/cfa.py`.

- [ ] **Step 5: Run the dump and the test**

Run: `uv run python dump_real.py && uv run pytest tests/test_dumps.py -v`
Expected: 2 PASS. The dump takes under 2 minutes; if not, run it in the background.

- [ ] **Step 6: Commit**

```bash
git add crates/grmono/examples/dump_cfa.rs experiments/moire/dump_real.py experiments/moire/moire/cfa.py experiments/moire/tests/test_dumps.py
git commit -m "Dump real GR IV block planes and the nine crops for fast gates"
```

### Task 2: Rust modes as baselines

**Files:**
- Create: `crates/grmono/examples/cfa_npy.rs`
- Create: `experiments/moire/moire/rust.py`
- Test: `experiments/moire/tests/test_rust_modes.py`

**Interfaces:**
- Produces:
  - `cfa_npy <dir> <stem>...` reads `<dir>/<stem>_v.npy` (`<f4` or `<f8`, 2D) and `<dir>/<stem>.json` (`pattern`, `neutral`, and `clip` as the name of a `_clip.npy` or absent). It writes `<dir>/<stem>_rpl.npy` (colour-aware pixel-local) and `<dir>/<stem>_rpe.npy` (pixel-edge), both `<f4`.
    - Samples are `round(v·64000) + 1024`, clamped to `[0, 65535]`, with black 1024 and white 65024. A site flagged clipped is set to 65024.
  - `moire.rust.rust_modes(cfas: list[Cfa]) -> list[dict[str, np.ndarray]]`, with keys `"rust_pixel_local"` and `"rust_pixel_edge"`. One process call per list, via a temp dir. It builds the example once if `target/release/examples/cfa_npy` is missing.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_rust_modes.py
def test_flat_grey_is_merge4():
    cfa, _ = mosaic(np.ones((64, 64, 3)) * 0.4 * NEUTRAL, RGGB, NEUTRAL, np.ones(3), None, 0)
    (r,) = rust_modes([cfa])
    for k in ("rust_pixel_local", "rust_pixel_edge"):
        np.testing.assert_allclose(r[k], np.minimum(merge4_up(cfa), 1), atol=2e-4)

@pytest.mark.skipif(not (DATA / "crops").exists(), reason="run dump_real.py")
def test_quantisation_round_trip_matches_dump():
    d = DATA / "crops" / "R0000508_plate"
    cfa = load_dump(d, "R0000508")
    (r,) = rust_modes([cfa])
    np.testing.assert_allclose(r["rust_pixel_local"], np.load(d / "R0000508_pl.npy"), atol=1e-3)
```

The second test accepts 1e-3 because the dump's `_pl` was computed on the
whole frame, with neighbours outside the crop. Compare the central 352²
only: slice `[16:-16, 16:-16]` on both.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_rust_modes.py -v`
Expected: FAIL, `ModuleNotFoundError: moire.rust`

- [ ] **Step 3: Write `cfa_npy.rs`**

Build a `CfaImage`: Bayer pattern from the json, `black` as 4 × 1024.0,
`white` 65024.0, `neutral` from the json. Then call `mono::pixel_local`
and `mono::pixel_edge` with `Weights::default()`. Copy `write_npy` from
`dump_cfa.rs`. The npy reader needs only to parse `'shape': (h, w)` and
`descr` from the header.

- [ ] **Step 4: Write `moire/rust.py`**

Write each Cfa's `v` and `clipped` plus a json to a `tempfile.TemporaryDirectory`, run the binary once with every stem, and read the outputs back.

- [ ] **Step 5: Run the tests**

Run: `uv run pytest tests/test_rust_modes.py -v`
Expected: 2 PASS

- [ ] **Step 6: Commit**

```bash
git add crates/grmono/examples/cfa_npy.rs experiments/moire/moire/rust.py experiments/moire/tests/test_rust_modes.py
git commit -m "Run grmono's colour-aware pixel-local and pixel-edge from Python"
```

### Task 3: Cases and the cache

**Files:**
- Create: `experiments/moire/moire/cases.py`
- Create: `experiments/moire/moire/cache.py`
- Modify: `.gitignore` (add `experiments/moire/cache/`)
- Test: `experiments/moire/tests/test_cache.py`

**Interfaces:**
- Consumes: `rust_modes` (Task 2), `scenes.SCENES`, `scenes.mosaic`, `registry.METHODS`.
- Produces:
  - `@dataclass Case`, with fields:
    - `cfa: Cfa`;
    - `truth: np.ndarray`;
    - `masks: dict[str, np.ndarray]` (bool; may be empty);
    - `mono_noisy: np.ndarray | None` (a simulated Monochrome capture, from Task 10 only).
  - `CASES: dict[str, Callable[[int, float | None, int], Case]]`, keyed by scene name, with arguments `(seed, iso, n)`. It is pre-filled from `SCENES`, using a centre `n×n` crop and the noise seed `100 + seed` as `tune.py` does. Task 10 adds the spectral scenes.
  - `case(name, seed, iso, n) -> Case`, cached.
  - `BASELINES = ("bilinear", "B_diffusion", "pixel_local", "rust_pixel_local", "rust_pixel_edge")`
  - `baseline(method, name, seed, iso, n) -> np.ndarray`, cached. The Rust baselines are computed in one batch per call to `warm(names, seeds, isos, n)`.
  - `cached(key: tuple, fn: Callable[[], Any]) -> Any`, stored as a pickle under `cache/<sha1>.pkl`.
  - `package_hash() -> str`: sha1 of every `moire/**/*.py` except `moire/ideas/` and `moire/gates/`, plus `results/tuning.csv`, plus the mtime of the `cfa_npy` binary.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cache.py
def test_cached_calls_fn_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    calls = []
    f = lambda: calls.append(1) or np.arange(3)
    cache.cached(("x",), f); cache.cached(("x",), f)
    assert len(calls) == 1

def test_cache_key_covers_package(tmp_path, monkeypatch):
    h1 = cache.package_hash()
    monkeypatch.setattr(cache, "_extra_bytes", lambda: b"cfa.py edited")
    assert cache.package_hash() != h1

def test_case_crop_and_baselines(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    c = cases.case("colour_edges", 0, None, 128)
    assert c.cfa.v.shape == (128, 128)
    cases.warm(["colour_edges"], [0], [None], 128)
    assert cases.baseline("rust_pixel_local", "colour_edges", 0, None, 128).shape == (128, 128)
```

`_extra_bytes` is the hook `package_hash` concatenates after the file
bytes. It returns `b""` normally and exists for this test.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_cache.py -v`
Expected: FAIL, `ModuleNotFoundError: moire.cache`

- [ ] **Step 3: Implement `cache.py` and `cases.py`**

Each cache key is `(package_hash(), *key)`. `baseline` calls `params.apply_tuned()` before any Python method, so B runs with its tuned settings.

- [ ] **Step 4: Run the tests and time a warm-up**

Run: `uv run pytest tests/test_cache.py -v && uv run python -c "import time;from moire import cases;t=time.time();cases.warm(cases.T1_SCENES_ALL,[0],[None,400],128);print(time.time()-t)"`
Expected: 3 PASS, then the warm-up time. Define `T1_SCENES_ALL` as `OLD_SCENES` for now. A second run prints under 1 s.

- [ ] **Step 5: Commit**

```bash
git add .gitignore experiments/moire/moire/cache.py experiments/moire/moire/cases.py experiments/moire/tests/test_cache.py
git commit -m "Cache mosaics and baselines, keyed by the whole package's source"
```

### Task 4: New metrics

**Files:**
- Modify: `experiments/moire/moire/metrics.py`
- Test: `experiments/moire/tests/test_metrics_new.py`

**Interfaces:**
- Produces, all skipping `BORDER` like the existing metrics:
  - `carrier_share(out, truth) -> float`: the error's energy within Chebyshev radius 0.03 cycles/photosite of (½, 0), (0, ½) and (½, ½), divided by the error's total energy.
  - `carrier_energy(out) -> float`: the same band energy for the output itself, over its energy above 0.25 cycles. For real crops, where there is no truth.
  - `psnr_masked(out, truth, mask) -> float`
  - `tone_error(out, truth, mask=None) -> float`: RMS of the 2×2-block-mean relative error `(ō − t̄)/t̄` over blocks with `t̄ > 0.02`.
  - `noise_curve(noisy, clean, bins=12) -> tuple[np.ndarray, np.ndarray]`: the clean level's bin centres, and the std of `noisy − clean` in each bin.
  - `noise_curve_error(out, clean, ref_noisy) -> float`: mean of `|log(σ_out/σ_ref)|` over bins both curves fill.
  - `nps_log_ratio(noise_a, noise_b) -> float`: mean `|log|` ratio of radially averaged power spectra, over 16 radial bins.
  - `flat_noise(out) -> float`: the noise level of a real crop with no truth. It is 1.4826 × the median absolute Laplacian (divided by √20) over the 25% of 8×8 tiles with the lowest gradient energy.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_metrics_new.py
def test_checkerboard_error_is_all_carrier():
    t = np.full((128, 128), 0.5); y, x = np.mgrid[:128, :128]
    assert carrier_share(t + 0.01 * (-1.0) ** (x + y), t) > 0.95

def test_white_noise_carrier_share_small():
    t = np.full((256, 256), 0.5)
    o = t + np.random.default_rng(0).normal(0, 0.01, t.shape)
    assert carrier_share(o, t) < 0.05

def test_tone_error_ignores_detail():
    t = np.full((64, 64), 0.5); y, x = np.mgrid[:64, :64]
    assert tone_error(t + 0.1 * (-1.0) ** x, t) < 1e-9
    assert abs(tone_error(t * 1.02, t) - 0.02) < 1e-9

def test_noise_curve_error_zero_for_same_model():
    rng = np.random.default_rng(1); clean = np.tile(np.linspace(0.05, 0.9, 256), (256, 1))
    a = clean + rng.normal(0, 1, clean.shape) * np.sqrt(1e-5 + 1e-3 * clean)
    b = clean + rng.normal(0, 1, clean.shape) * np.sqrt(1e-5 + 1e-3 * clean)
    assert noise_curve_error(a, clean, b) < 0.05
    assert noise_curve_error(clean + 2 * (a - clean), clean, b) > 0.6
```

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_metrics_new.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: Implement the seven functions in `metrics.py`**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_metrics_new.py tests/test_metrics.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/metrics.py experiments/moire/tests/test_metrics_new.py
git commit -m "Metrics for grid share, tone, and noise against a Monochrome capture"
```

### Task 5: Invariants as a library, and the budget runner

**Files:**
- Create: `experiments/moire/moire/invariants.py`
- Modify: `experiments/moire/tests/test_invariants.py` (use the library)
- Create: `experiments/moire/moire/budget.py`
- Test: `experiments/moire/tests/test_budget.py`

**Interfaces:**
- Produces:
  - `invariants.check(method: Callable[[Cfa], np.ndarray], griddy=False, mirror_tol=1e-6) -> dict[str, str | None]`, keyed `clip_rule`, `dark_noise_finite`, `phase_invariance`, `red_weights_flat_neutral` and `flat_colour_borders`. The value is `None` on a pass, or the failure message. These are the same five checks as in `tests/test_invariants.py`, moved without being changed.
  - `budget.run(fn: Callable[[], T], seconds: float) -> tuple[T | None, float, bool]`, returning `(result, elapsed, timed_out)`. It runs `fn` in a `multiprocessing` child (fork). On timeout it terminates and joins the child.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_budget.py
def test_budget_returns_result():
    r, dt, to = budget.run(lambda: 41 + 1, 5)
    assert (r, to) == (42, False)

def test_budget_timeout_kills_and_records():
    before = set(multiprocessing.active_children())
    r, dt, to = budget.run(lambda: time.sleep(30), 0.5)
    assert to and r is None and dt < 3
    assert set(multiprocessing.active_children()) == before
```

Rewrite `tests/test_invariants.py` as one parametrised test that asserts
`invariants.check(METHODS[name], griddy=name in GRIDDY, mirror_tol=...)`
has no failures. Keep the two `xfail`s: they become `griddy=True`, which
skips the clip-rule, red-weights and flat-colour checks.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_budget.py -v`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Step 3: Implement `budget.py` and `invariants.py`**

- [ ] **Step 4: Run the tests, including the rewritten invariants**

Run: `uv run pytest tests/test_budget.py tests/test_invariants.py -q`
Expected: all PASS, and the same set of passes and xfails as before the move.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/invariants.py experiments/moire/moire/budget.py experiments/moire/tests/test_budget.py experiments/moire/tests/test_invariants.py
git commit -m "Invariants as a library, and a wall-clock budget runner"
```

### Task 6: The ladder

**Files:**
- Create: `experiments/moire/moire/ideas/__init__.py`
- Create: `experiments/moire/ladder.py`
- Test: `experiments/moire/tests/test_ladder.py`

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces:
  - `@dataclass Idea`, with fields:
    - `name: str`;
    - `method: Callable[..., np.ndarray]`, called as `method(cfa, **params)`;
    - `home: tuple[str, ...]` (case names);
    - `bar: Callable[[dict[str, dict]], tuple[bool, str]]`, which takes the per-scene result dicts and returns pass/fail with a reason;
    - `base: str = "rust_pixel_local"`;
    - `extra: tuple[str, ...] = ()` (metric names from `metrics` to add per scene);
    - `real: bool = True`;
    - `real_bar: Callable[[dict[str, dict]], tuple[bool, str]] | None = None`, which takes per-crop dicts `{carrier_energy, carrier_energy_base, flat_noise, flat_noise_base}` and is checked at T2 only.
  - `ideas.REGISTRY: dict[str, Idea]`. Each idea module registers itself on import, and `ideas/__init__.py` imports them all.
  - `ladder.t0(idea) -> dict`: invariants on 64² crops of the sentinel scenes, plus timing on one 256² case (fails if > 1 s).
  - `ladder.t1(idea, params={}) -> dict`
  - `ladder.t2(idea, params={}) -> dict`
  - `ladder.tune(idea, settings: list[dict]) -> dict`: successive halving within the Global Constraints' limits. Returns the chosen params.
  - Each per-scene result dict has the keys `psnr`, `best_base`, `best_base_name`, `fd`, `fd_B`, `admissible`, plus any `extra` metric. For extra metrics, `best_base` is the best baseline's value of that metric under the key `<metric>_base`.
  - Each call appends one row to `results/ladder.csv`: `time, idea, tier, params, pass, reason, worst_sentinel_db, worst_fd_ratio, seconds`.
  - CLI: `uv run python ladder.py <idea> <t0|t1|t2|tune> [json params]`

**The ladder's rules:**
- **T1** runs `idea.home + SENTINELS` (deduplicated), at seed 0, noise `None` and 400, 128². It passes if all of the following hold:
  - `idea.bar` passes;
  - every sentinel is within −0.1 dB of its best baseline;
  - every scene is admissible.
- **T2** runs every scene in `CASES` at seeds 2–4, noise `None`, 4000 and 400, 256². With `idea.real`, it also adds `carrier_energy` and `flat_noise` on the nine real crops, for the idea and for its base, and applies `idea.real_bar` if one is set.
- Every tier runs inside `budget.run` with its limit.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_ladder.py
IDENT = Idea("ident", lambda cfa: np.minimum(pixel_local(cfa), 1), home=("colour_edges",),
             bar=lambda r: (True, "ok"))

def test_t1_on_base_passes_and_is_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    r = ladder.t1(IDENT)
    assert r["pass"] and r["seconds"] < 60
    assert len((tmp_path / "l.csv").read_text().splitlines()) == 1

def test_t1_fails_harmful_idea(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "CSV", tmp_path / "l.csv")
    bad = Idea("bad", lambda cfa: merge4_up(cfa) * 0.9, home=("colour_edges",), bar=lambda r: (True, ""))
    assert not ladder.t1(bad)["pass"]

def test_tune_respects_eval_cap(monkeypatch):
    calls = []
    monkeypatch.setattr(ladder, "t1", lambda idea, params={}, **k: calls.append(params) or {"pass": True, "score": -len(calls)})
    ladder.tune(IDENT, [{"a": i} for i in range(6)])
    assert len(calls) <= 12
```

Python's first pixel-local stands in for the base, so the test needs no
binary. `score` for halving is the mean home-scene
`psnr − best_base`, over admissible results only.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_ladder.py -v`
Expected: FAIL, `ModuleNotFoundError: ladder`

- [ ] **Step 3: Implement `ideas/__init__.py` (the `Idea` dataclass and `REGISTRY`) and `ladder.py`**

`tune` evaluates the first 6 settings with a T1 restricted to `idea.home`,
keeps the best 2, and runs full `t1` on those. If the winner holds the
first or last value of any parameter in `settings`, it runs up to 4
more settings: the builder steps one grid step past that edge.

- [ ] **Step 4: Run the tests, then the harness's done check**

Run: `uv run pytest tests/test_ladder.py -v`
Expected: 3 PASS

Register a temporary `ident_rust` idea whose method is the Rust pixel-local, then run `uv run python ladder.py ident_rust t1` twice.
Expected: the second run prints `seconds` < 60, the spec's harness-done criterion. Remove the temporary idea afterwards.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/ladder.py experiments/moire/moire/ideas/__init__.py experiments/moire/tests/test_ladder.py
git commit -m "Ladder: budgeted T0/T1/T2 tiers, kill bars and successive-halving tuning"
```

**Checkpoint A:** if Phase A has taken more than an hour, stop and tell the
user what is slow before going on.

---

## Phase B: Gates

### Task 7: Sensor model

**Files:**
- Create: `experiments/moire/moire/spectral/__init__.py`
- Create: `experiments/moire/moire/spectral/sensor.py`
- Test: `experiments/moire/tests/test_sensor.py`

**Interfaces:**
- Produces:
  - `WL = np.arange(400, 701, 10)` (31 bands)
  - `basis() -> (8, 31)`: raised cosines whose sum is 1 at every wavelength. So weights in [0, 1] give reflectance in [0, 1].
  - `cfa_curves() -> (3, 31)`: R, G, B, each = Gaussian dye × `silicon()` × `ir_cut()`.
  - `mono_curve() -> (31,)` = `silicon() × ir_cut()`
  - `silicon() -> (31,)`: linear, 0.45 at 400 nm, 0.65 at 600 nm, 0.55 at 700 nm.
  - `ir_cut() -> (31,)`: a logistic at 680 nm, width 8 nm.
  - `blackbody(T) -> (31,)`, `sodium() -> (31,)` (Gaussian at 589 nm, FWHM 5 nm, on the 1 nm grid then box-averaged to 10 nm), `led_white() -> (31,)`, `led_red() -> (31,)`: lights, each normalised to max 1.
  - `LIGHTS: dict[str, np.ndarray]`, with keys `d65` (blackbody 6500), `tungsten` (2856), `sodium`, `led_white` and `led_red`.
  - `response(refl (...,31), light (31,)) -> (..., 4)`: camera R, G, B and mono, scaled so a perfect white under `light` gives max(R, G, B) = 1.
  - `neutral(light) -> (3,)`: the camera's response to white, normalised to max 1.
  - `photon_ratio(light) -> float`: ρ = Σ(mono_curve·light) / max_c Σ(cfa_curve_c·light). It is how many more photons a Monochrome site collects than the colour sensor's fullest channel.
  - Starting dye centres and widths: R 600/35, G 535/40, B 460/30 nm. The builder may move the R and B centres by up to ±20 nm to pass the realism test, and must record the final values.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_sensor.py
def test_basis_partition_of_unity():
    np.testing.assert_allclose(sensor.basis().sum(0), 1, atol=1e-9)

def test_realism_wb_against_gr_iv():
    metas = [json.loads(p.read_text()) for p in (DATA / "blocks").glob("*.json")]
    med = np.median([np.array(m["neutral"]) / max(m["neutral"]) for m in metas], 0)
    np.testing.assert_allclose(sensor.neutral(sensor.LIGHTS["d65"]), med, rtol=0.10)

def test_sodium_collapses_colour():
    rng = np.random.default_rng(0)
    refl = rng.uniform(0, 1, (200, 8)) @ sensor.basis()
    rgb = sensor.response(refl, sensor.LIGHTS["sodium"])[:, :3]
    chroma = rgb / rgb.sum(1, keepdims=True)
    assert chroma.std(0).max() < 0.01
```

The realism test uses the median over all 30 samples: most are daylight.
If the GR IV's typical neutral is nowhere near any plausible curve, the
fit's limits fail it, and Phase C's spectral scenes carry that caveat in
the report.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_sensor.py -v`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Step 3: Implement `sensor.py`**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_sensor.py -v`
Expected: 3 PASS

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/spectral experiments/moire/tests/test_sensor.py
git commit -m "Synthetic spectral sensor: Bayer curves, Monochrome curve, lights"
```

### Task 8: Real-data gates (3, 5, 8, 11)

**Files:**
- Create: `experiments/moire/moire/gates/__init__.py`
- Create: `experiments/moire/moire/gates/ca.py`
- Create: `experiments/moire/moire/gates/glow.py`
- Create: `experiments/moire/moire/gates/noise.py`
- Create: `experiments/moire/moire/gates/palette.py`
- Create: `experiments/moire/gates.py`
- Test: `experiments/moire/tests/test_gates_real.py`

**Interfaces:**
- Consumes: `load_blocks` (Task 1), `sensor` (Task 7), `budget.run`.
- Produces:
  - `@dataclass GateResult`, with fields:
    - `idea: str`;
    - `alive: bool`;
    - `value: float` (the number the kill rule reads);
    - `threshold: float`;
    - `detail: dict` (per-file numbers).
  - `ca.measure(planes) -> CaFit`, where `CaFit` holds:
    - `centre: (2,)`;
    - `k: dict[str, float]` (the radial magnification of `"R"` and `"B"` against G);
    - `t: dict[str, (2,)]` (constant offsets);
    - `shift_outer: dict[str, float]` (shift at 0.9 × r_max, in photosites).

    It phase-correlates R and B against the mean of the two G planes on 64×64-block tiles, with a parabolic sub-pixel peak, and fits `shift = t + k·(p − centre)` by least squares. Shared with idea 3.
  - `ca.planes_of(cfa) -> (4,by,bx)`: a Cfa's block planes in pattern order. Ideas use it to call `measure`.
  - `ca.gate() -> GateResult`: the value is the median over frames of `max(shift_outer)`. It is alive if ≥ 0.25 photosite.
  - `glow.find_cores(clipped (by,bx)) -> labels`: connected regions of ≥ 4 clipped blocks. Shared with idea 5.
  - `glow.reach_blocks(planes, clipped) -> list[int]`: the reach per core, in blocks.
  - `glow.gate() -> GateResult`: for each core, it measures the log-chroma spread (MAD) in rings 1..10 blocks out, using unclipped blocks only. Per core, the reach is the last ring with spread < 0.05. The value is the median reach in photosites (2 × blocks); alive if ≥ 10.
  - `noise.gate() -> GateResult`:
    - per file, fit `(a, b)` from same-plane second differences;
    - take the files with the lowest, median and highest fitted `a + 0.18·b`;
    - for each, predict the noise ratio at mid-grey (0.18) between pixel-local output and a Monochrome site, using `sensor.photon_ratio(LIGHTS["d65"])`;
    - the value is `max |ratio − 1|` over the three; alive if > 0.15.
  - `palette.uncovered_share(planes, k) -> float`: for one frame.
  - `palette.gate() -> GateResult`:
    - per file, run k-means on log(R/G), log(B/G) of unclipped blocks with G > 0.02 (a 10% subsample, K = 256, `scipy.cluster.vq.kmeans2`, seed 0);
    - measure the share of all such blocks farther than 0.1 from every centre;
    - the value is the median share; alive if ≤ 0.20;
    - also record the K needed for 95% coverage (from K in {32, 64, 128, 256}).
  - CLI: `uv run python gates.py [ca glow noise palette spectral grain]`. It prints a table and appends to `results/gates.csv`, running each gate inside `budget.run(..., 120)`.

- [ ] **Step 1: Write the failing tests: each measurer on a planted effect**

```python
# tests/test_gates_real.py
def test_ca_recovers_planted_magnification():
    planes = synthetic_block_planes(seed=0)          # helper: textured neutral scene, (4, 512, 768)
    planes[0] = radial_scale(planes[0], 1.002)       # R magnified 0.2%
    fit = ca.measure(planes)
    assert abs(fit.k["R"] - 0.002) < 0.0005 and abs(fit.k["B"]) < 0.0005

def test_glow_reach_of_uniform_glow():
    planes, clipped = lamp_planes(chroma=(0.6, 0.3, 0.1), glow_blocks=12)  # helper
    assert glow.reach_blocks(planes, clipped)[0] >= 10

def test_palette_two_colours_fully_covered():
    planes = two_colour_planes()                     # helper
    assert palette.uncovered_share(planes, k=4) < 0.01
```

The helpers live in `tests/gate_helpers.py`. Each builds the small synthetic
input its name says, with `scipy.ndimage`.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_gates_real.py -v`
Expected: FAIL, `ModuleNotFoundError: moire.gates`

- [ ] **Step 3: Implement the four modules and `gates.py`**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_gates_real.py -v`
Expected: 3 PASS

- [ ] **Step 5: Run the gates on real data**

Run: `uv run python gates.py ca glow noise palette`
Expected: one row per gate in `results/gates.csv`, each finishing under 120 s. Record whether each idea is alive.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/gates experiments/moire/gates.py experiments/moire/tests/test_gates_real.py experiments/moire/tests/gate_helpers.py experiments/moire/results/gates.csv
git commit -m "Gates for CA, lamp glow, Monochrome noise and palettes on real samples"
```

### Task 9: Model gates (4a, 4b, 7)

**Files:**
- Create: `experiments/moire/moire/gates/spectral.py`
- Create: `experiments/moire/moire/gates/grain.py`
- Create: `experiments/moire/moire/spectral/solid.py`
- Test: `experiments/moire/tests/test_gates_model.py`

**Interfaces:**
- Consumes: `sensor`, `cases.baseline`, `metrics.carrier_share`, the crops from Task 1.
- Produces:
  - `solid.hull(light) -> scipy.spatial.Delaunay` of the feasible (r, g) chromaticities, where r = R/(R+G+B) and g = G/(R+G+B). It is built from the optimal colours: reflectances 0 or 1 with one or two transitions over `WL`, about 31² of them. Shared with idea 4.
  - `solid.light_from_neutral(neutral (3,)) -> str`: the `LIGHTS` key, or the nearest blackbody among 2500–7500 K in steps of 250 K as `"bb<T>"`, minimising the log-chroma distance between `sensor.neutral(light)` and `neutral`.
  - `spectral.gate_tone() -> GateResult` (4a):
    - draw 10,000 random weights uniform in [0, 1] over `basis()`, under each light;
    - for each light, fit the least-squares `w` with `R,G,B @ w ≈ mono`;
    - the value is the worst light's 99th percentile of `|err| / mono`; alive if ≥ 0.02.
  - `spectral.gate_feasible() -> GateResult` (4b):
    - on the nine crops, take the implied block colour from the Rust pixel-local, `(v / out)` per site;
    - its inverse is the colour response in each 2×2 block;
    - count the share of blocks with chroma outside `hull(light_from_neutral(cfa.neutral))`;
    - alive if ≥ 0.001.
  - `grain.gate() -> GateResult` (7): mean `carrier_share` over `OLD_SCENES`, at seed 0, noise `None` and 400, at 128², for `rust_pixel_local` and `B_diffusion` (cached). The value is the larger of the two; alive if ≥ 0.20.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_gates_model.py
def test_hull_contains_greys_and_excludes_impossible():
    h = solid.hull(sensor.LIGHTS["d65"])
    n = sensor.neutral(sensor.LIGHTS["d65"]); grey = n / n.sum()
    assert h.find_simplex(grey[:2]) >= 0
    assert h.find_simplex(np.array([0.98, 0.01])) < 0   # pure red past the dye's reach

def test_light_from_neutral_round_trip():
    assert solid.light_from_neutral(sensor.neutral(sensor.blackbody(3000))) in ("bb2750", "bb3000", "bb3250")
```

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_gates_model.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `solid.py`, `gates/spectral.py` and `gates/grain.py`, and register `spectral` and `grain` in `gates.py`**

- [ ] **Step 4: Run the tests, then the gates**

Run: `uv run pytest tests/test_gates_model.py -v && uv run python gates.py spectral grain`
Expected: 2 PASS, then 3 more rows in `results/gates.csv`, each under 120 s.

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/gates experiments/moire/moire/spectral/solid.py experiments/moire/tests/test_gates_model.py experiments/moire/results/gates.csv experiments/moire/gates.py
git commit -m "Gates for spectral tone, feasible colour and leftover grid"
```

**Checkpoint B: show the user the gate table** (`results/gates.csv`),
then go on without waiting.
- An idea whose gate failed is killed. Skip its task in Phase D and give its
  number in the report.
- Idea 4 survives if either 4a or 4b is alive. Task 15 then builds only the
  live half.
- Ideas 7 and 8 have separate gates and separate tasks.
- If none of 4, 5 and 8 is alive, skip Phase C.

---

## Phase C: Spectral scenes (only if 4, 5 or 8 survived)

### Task 10: Spectral cases

**Files:**
- Create: `experiments/moire/moire/spectral/render.py`
- Create: `experiments/moire/moire/spectral/scenes.py`
- Modify: `experiments/moire/moire/cases.py` (register spectral cases)
- Test: `experiments/moire/tests/test_spectral_scenes.py`

**Interfaces:**
- Consumes: `sensor`, `scenes` (RGB), `Case`, `CASES`.
- Produces:
  - `render.lift(rgb_wb (...,3)) -> weights (...,8)`: a fixed linear least-squares map from white-balanced RGB to basis weights under D65, clipped to [0, 1]. Round trip within 1% for colours inside [0.05, 0.95]³.
  - `render.spectral_case(weights_img (n,n,8), light (31,) | None, *, illum=None, glow=None, iso, seed, ca=None) -> Case`. `glow` adds unreflected light: a list of `(spectrum (31,), intensity (n,n))`. `illum` is a list of `(spectrum, intensity (n,n))` that replaces the single `light`. `ca` maps `"R"` and `"B"` to a magnification, applied to that channel image about the centre with `scipy.ndimage.map_coordinates`, order 3.
    - The camera's neutral is `sensor.neutral` of the dominant light.
    - `truth` is the Monochrome response, scaled so white under the dominant light reaches merge 4's white point. With `ca`, the Monochrome image is the least-squares RGB→mono combination of the CA'd channel images; the weights are the ones gate 4a fits.
    - `mono_noisy` is the truth with Poisson and read noise at `iso × sensor.photon_ratio(light)` photons, or `None` when `iso is None`.
  - Registered in `CASES` (spectral, built only for surviving ideas):
    - `s_red_light` (the RGB scene lifted, under `led_red` plus d65 ambient);
    - `s_colour_zoneplate` (lifted, d65);
    - `patch_chart` (24 saturated and 6 neutral patches, d65, with masks `"neutral"` and `"saturated"`);
    - `night_street` (masks `"glow"` and `"core"`);
    - `grey_ramps` (three horizontal ramps from 0.02 to 0.9, d65);
    - `ca_chart` (masks `"outer"` for r > 0.5·r_max and `"centre"` for r < 0.25·r_max; magnification R +0.15%, B −0.15%, which gives about 0.4 photosite at the corners of 256²);
    - `materials` (8 materials with Voronoi borders, fine brightness texture inside each, and one slow gradient quadrant; mask `"gradient"`).
  - `T1_SCENES_ALL` now includes the registered spectral scenes.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_spectral_scenes.py
def test_lift_round_trip():
    rgb = np.random.default_rng(0).uniform(0.05, 0.95, (500, 3))
    back = sensor.response(render.lift(rgb) @ sensor.basis(), sensor.LIGHTS["d65"])[:, :3]
    back /= sensor.neutral(sensor.LIGHTS["d65"])
    assert np.median(np.abs(back - rgb) / rgb) < 0.01

def test_flat_grey_truth_is_merge4():
    c = render.spectral_case(np.full((64, 64, 8), 0.4), sensor.LIGHTS["d65"], iso=None, seed=0)
    np.testing.assert_allclose(merge4_up(c.cfa), c.truth, rtol=1e-3)

def test_night_street_masks_and_noise():
    c = cases.case("night_street", 0, 400, 128)
    assert c.masks["glow"].any() and c.cfa.clipped.any() and c.mono_noisy is not None
```

`test_flat_grey_truth_is_merge4` pins the units: a grey's mono value
equals merge 4's, so spectral truth and the existing methods agree
wherever colour doesn't matter.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_spectral_scenes.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `render.py`, `scenes.py` and the registration**

Render the scenes at 4× and box-average them, as `scenes._down` does,
working on the 8 basis weights (or 4 channel images), never on 31 bands.
That keeps memory under 200 MB at 512².

- [ ] **Step 4: Run the tests, then warm the cache**

Run: `uv run pytest tests/test_spectral_scenes.py -v && uv run python -c "from moire import cases; cases.warm(cases.T1_SCENES_ALL,[0],[None,400],128)"`
Expected: 3 PASS, and the warm-up finishes (run it in the background if it is slow).

- [ ] **Step 5: Commit**

```bash
git add experiments/moire/moire/spectral experiments/moire/moire/cases.py experiments/moire/tests/test_spectral_scenes.py
git commit -m "Spectral scenes: Monochrome truth, narrowband lights, CA chart, materials"
```

---

## Phase D: The ideas, in the spec's order: 5, 7, 8, 3, 4, 11

Every idea task ends with the same climb. It is written out in Task 11 and
referred to as **the climb** afterwards:

1. `uv run python ladder.py <idea> t0`: it must pass.
2. `uv run python ladder.py <idea> tune '<settings json>'` with the task's 6 settings. This includes the full T1 on the best two.
3. On a T1 miss, make **one** revision. The task names the revision to try. Then run `t1` once more. A second miss parks the idea: record it and go to the next task.
4. On a pass, start `uv run python ladder.py <idea> t2 '<params>'` in the background, and begin the next task. When it finishes, read its row. The idea is **promoted** if T2 agrees with T1 (the bar still holds on seeds 2–4); otherwise it is **parked**.
5. Commit the module, its tests and the `results/ladder.csv` rows.

### Task 11: Idea 5, light-source-aware gains

**Files:**
- Create: `experiments/moire/moire/ideas/lights.py`
- Test: `experiments/moire/tests/test_idea_lights.py`

**Interfaces:**
- Consumes: `gates.glow.find_cores`, `rust.rust_modes`, `compose.apply_clip_rule`, `baselines._shares`.
- Produces:
  - `lamp_chroma(cfa, labels) -> np.ndarray (n,3)`: the median raw block response in rings 1–3 blocks outside each core. It **excludes any block with a clipped site**, normalised to sum 1.
  - `lamp_gains(cfa, chroma (3,)) -> (4,)`: per pattern position, `M(c)/c_pos`, where `M` is merge 4's block formula. An even patch of that colour then reads merge 4's value.
  - `lights_method(cfa, glow_r=20.0, tol=0.05) -> np.ndarray`:
    - membership `m_j = exp(-d_j²/(2·tol²)) · exp(-dist_j/glow_r)`, where `d_j` is the distance from the block's chroma, smoothed with sigma 1.5 blocks, to the lamp's (in log-chroma), and `dist_j` is the distance in blocks to core j;
    - if Σm > 1, scale the memberships to sum to 1;
    - output `Σ m_j·k_j·v + (1−Σm)·base`, with base = Rust pixel-local, then the clip rule.
  - Registered as `Idea("lights", lights_method, home=("night_street", "red_light"), bar=...)`, where the bar is: `night_street` glow-mask PSNR ≥ best base + 1.0 dB. `real_bar`: `carrier_energy` on the `taillights` and `streetlamp` crops ≤ 0.5 × the base's.
  - Extra metric: `psnr_masked` on `"glow"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_lights.py
def test_flat_lamp_colour_patch_reads_merge4():
    c = (0.7, 0.25, 0.05)
    cfa, _ = mosaic(np.ones((64, 64, 3)) * np.array(c) * 0.5, RGGB, NEUTRAL, np.ones(3), None, 0)
    k = lights.lamp_gains(cfa, np.array(c) / sum(c))
    out = k[pos_map(cfa)] * cfa.v
    np.testing.assert_allclose(out, merge4_up(cfa), rtol=1e-6)

def test_lamp_chroma_skips_clipped_blocks():
    cfa, labels = lamp_scene(ring_clip_channel="R")   # helper: ring 1 has R clipped
    np.testing.assert_allclose(lights.lamp_chroma(cfa, labels)[0], TRUE_CHROMA, atol=0.01)

def test_lights_no_effect_returns_base():
    cfa, _ = mosaic(SCENES["colour_edges"](0)[:96, :96], RGGB, NEUTRAL, np.ones(3), None, 0)
    np.testing.assert_array_equal(lights.lights_method(cfa), rust_modes([cfa])[0]["rust_pixel_local"])
```

`pos_map(cfa)` gives each site's pattern position (0–3). `lamp_scene` and
`TRUE_CHROMA` go in `tests/gate_helpers.py`.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_lights.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `lights.py` and register it**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_idea_lights.py -v`
Expected: 3 PASS

- [ ] **Step 5: The climb**

Run: `uv run python ladder.py lights t0`
Expected: PASS

Run: `uv run python ladder.py lights tune '[{"glow_r":10,"tol":0.05},{"glow_r":20,"tol":0.05},{"glow_r":40,"tol":0.05},{"glow_r":10,"tol":0.1},{"glow_r":20,"tol":0.1},{"glow_r":40,"tol":0.1}]'`
Expected: a T1 row with `pass` 1 or 0.

**The revision, on a miss:** add the spec's optional global mode. If one
lamp's chroma explains over 60% of the frame's unclipped blocks within
`tol`, use its gain wherever its membership (without the distance term)
exceeds 0.5. Run `t1` once more.

On a pass: run `uv run python ladder.py lights t2 '<params>'` in the background.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/ideas/lights.py experiments/moire/tests/test_idea_lights.py experiments/moire/results/ladder.csv
git commit -m "Idea 5: light-source-aware gains"
```

### Task 12: Idea 7, grid to grain

**Files:**
- Create: `experiments/moire/moire/ideas/grain.py`
- Test: `experiments/moire/tests/test_idea_grain.py`

**Interfaces:**
- Consumes: `rust_modes`, `cases.cached`.
- Produces:
  - `blue_noise(n=64) -> np.ndarray`: a deterministic void-and-cluster ranking in [0, 1), cached via `cache.cached(("blue_noise", n), ...)`.
  - `phase_outputs(cfa) -> np.ndarray (4,H,W)`: the Rust pixel-local on the mosaic cropped by (dy, dx) ∈ {0,1}². Each crop gets the pattern that offset implies. Results are placed back at their sites; the first row or column of a shifted crop is filled from the unshifted output.
  - `grain_method(cfa, mode="phase", strength=1.0) -> np.ndarray`:
    - `phase`: pick `phase_outputs[min(int(4·bn), 3)]` per site, where `bn` is the tiled blue noise. With `strength < 1`, blend with phase 0: `(1−s)·out0 + s·picked`.
    - `estimator`: `where(bn < 0.5·strength, rust_pixel_edge, rust_pixel_local)`.
    - The clip rule applies after either.
  - Registered as `Idea("grain", grain_method, home=("red_light", "colour_edges"), extra=("carrier_share",))`. The bar, on home scenes against the Rust pixel-local: mean `carrier_share` ≤ 0.5 × the base's, and PSNR ≥ base − 0.3 dB.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_grain.py
def test_blue_noise_has_little_low_frequency():
    bn = grain.blue_noise(64)
    P = np.abs(np.fft.fft2(bn - bn.mean())) ** 2
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(64), np.fft.fftfreq(64)))
    assert P[f < 0.1].sum() / P.sum() < 0.1 * (f < 0.1).mean()

def test_grain_flat_grey_unchanged():
    cfa, _ = mosaic(np.ones((64, 64, 3)) * 0.4 * NEUTRAL, RGGB, NEUTRAL, np.ones(3), None, 0)
    np.testing.assert_allclose(grain.grain_method(cfa), np.minimum(merge4_up(cfa), 1), atol=2e-4)

def test_grain_odd_shape_and_deterministic():
    cfa, _ = mosaic(SCENES["texture"](0)[:66, :70], RGGB, NEUTRAL, np.ones(3), None, 0)
    a, b = grain.grain_method(cfa), grain.grain_method(cfa)
    assert a.shape == (66, 70) and np.array_equal(a, b)
```

The first test's threshold: the low-frequency share is under 10% of white
noise's, whose share equals the band's area fraction.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_grain.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `grain.py` and register it**

Batch the 4 phase crops into one `rust_modes` call.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_idea_grain.py -v`
Expected: 3 PASS

- [ ] **Step 5: The climb**

The settings: `mode` in {phase, estimator} × `strength` in {0.5, 0.75, 1.0}.

**The revision, on a miss:** use 8 candidates per site instead of 4, by
adding the Python `B_diffusion` output at each of the four phases. Pick
by `min(int(8·bn), 7)`.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/ideas/grain.py experiments/moire/tests/test_idea_grain.py experiments/moire/results/ladder.csv
git commit -m "Idea 7: scramble the leftover grid into blue-noise grain"
```

### Task 13: Idea 8, Monochrome noise (and 7 + 8 together)

**Files:**
- Modify: `experiments/moire/moire/baselines.py` (factor out `pixel_local_gains`)
- Create: `experiments/moire/moire/ideas/mononoise.py`
- Test: `experiments/moire/tests/test_idea_mononoise.py`

**Interfaces:**
- Consumes: `noise.estimate_noise`, `sensor` (ρ), `grain.grain_method` (if idea 7 is alive).
- Produces:
  - `baselines.pixel_local_gains(cfa, sigma=LOCAL_GAIN_SIGMA) -> (H,W)`: the per-site `k`. `pixel_local` is rewritten to use it, with byte-identical output (`tests/test_baselines.py` keeps passing).
  - `mono_model(ab: tuple[float,float], rho: float) -> tuple[float,float]` gives `(a, b/ρ)` in output units: read noise per site is unchanged, and shot noise falls by ρ.
  - `mononoise_method(cfa, base="rust_pixel_local", win=2.0) -> np.ndarray`:
    1. `σ_out² = (a + b·max(v,0))·k²`, using `pixel_local_gains` for `k`.
    2. `σ_mono² = a_m + b_m·max(out,0)`.
    3. Where `σ_out² > σ_mono²`: a Wiener shrink toward the Gaussian low-pass of the output (sigma `win`), `out = low + w·(out − low)`, with `w = max(0, 1 − (σ_out² − σ_mono²)/var_local)`, where `var_local` is the Gaussian-weighted local variance of `out − low`.
    4. Where `σ_out² < σ_mono²`: add `N(0,1)·sqrt(σ_mono² − σ_out²)` from `np.random.default_rng(zlib.crc32(cfa.v.tobytes()))`.
    5. The clip rule last.
  - `grain_mono_method(cfa, **p) = mononoise_method` with base `grain_method`'s output (only if idea 7 was promoted or passed T1).
  - Registered as `Idea("mononoise", ..., home=("grey_ramps",), extra=("noise_curve_error",), real=False)`. The bar, at both noise levels T1 runs: `noise_curve_error` against `case.mono_noisy` ≤ 0.5 × the best baseline's, and at gain 400 the PSNR against `truth` ≥ the best baseline's.
  - The ladder's `extra` metrics get `case.mono_noisy` as their reference when the metric name is `noise_curve_error`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_mononoise.py
PL_DIGEST = "<sha1 recorded in Step 0>"

def test_pixel_local_refactor_identical():
    cfa, _ = mosaic(SCENES["texture"](1)[:96, :96], RGGB, NEUTRAL, np.ones(3), 400, 7)
    assert hashlib.sha1(baselines.pixel_local(cfa).tobytes()).hexdigest() == PL_DIGEST
    assert baselines.pixel_local_gains(cfa).shape == cfa.v.shape

def test_mono_noise_deterministic():
    c = cases.case("grey_ramps", 0, 400, 128)
    a, b = mononoise.mononoise_method(c.cfa), mononoise.mononoise_method(c.cfa)
    assert np.array_equal(a, b)
    c2 = cases.case("grey_ramps", 1, 400, 128)
    assert not np.array_equal(a, mononoise.mononoise_method(c2.cfa))

def test_noise_matches_mono_on_ramps():
    c = cases.case("grey_ramps", 0, 400, 256)
    out = mononoise.mononoise_method(c.cfa)
    assert noise_curve_error(out, c.truth, c.mono_noisy) < 0.15
```

**Step 0, before anything else:** run that `mosaic` call on the current
`pixel_local` and paste the sha1 into `PL_DIGEST`. That pins the refactor to
the old output, byte for byte.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_mononoise.py -v`
Expected: FAIL

- [ ] **Step 3: Refactor `pixel_local`, then implement `mononoise.py` and register it**

- [ ] **Step 4: Run the tests and the old baselines**

Run: `uv run pytest tests/test_idea_mononoise.py tests/test_baselines.py tests/test_invariants.py -q`
Expected: all PASS

- [ ] **Step 5: The climb**

The settings: `win` in {1, 2, 4} × `base` in {rust_pixel_local, rust_pixel_edge}.

**The revision, on a miss:** replace the Wiener shrink with a two-level
Haar soft threshold at the known excess variance, per subband.

If both 7 and 8 pass T1, also register `Idea("grain_mono", grain_mono_method, home=("grey_ramps", "red_light"), extra=("noise_curve_error", "carrier_share"))`. Its bar is both bars at once, and its T2 runs instead of the two separate T2s.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/baselines.py experiments/moire/moire/ideas/mononoise.py experiments/moire/tests/test_idea_mononoise.py experiments/moire/results/ladder.csv
git commit -m "Idea 8: match a Monochrome sensor's noise; 7+8 combined"
```

### Task 14: Idea 3, lens CA

**Files:**
- Create: `experiments/moire/moire/ideas/ca.py`
- Test: `experiments/moire/tests/test_idea_ca.py`

**Interfaces:**
- Consumes: `gates.ca.measure`, `baselines.pixel_local_gains`, `rust_modes`.
- Produces:
  - `aligned_cfa(cfa, fit: CaFit) -> Cfa`: R and B sites take their own channel's value at the CA-corrected position. That is interpolated (order 1) on the channel's own site lattice, with the inverse of `fit`'s radial model.
  - `ca_method(cfa, apply="own", min_shift=0.1) -> np.ndarray`:
    - if `max(fit.shift_outer) < min_shift`, return the Rust pixel-local unchanged;
    - otherwise, compute gains with `pixel_local_gains(aligned_cfa(cfa, fit))`;
    - `apply="own"` multiplies the original `cfa.v` (modelling CA: the output keeps the lens's CA, as a Monochrome would);
    - `apply="aligned"` multiplies the aligned values (removing CA).
    - Clip rule last.

    The two `apply` values are the spec's model-or-remove question, settled by measurement.
  - Registered as `Idea("ca", ca_method, home=("ca_chart", "colour_edges"), extra=("psnr_masked",))`. The bar on `ca_chart`: `"outer"` PSNR ≥ best base + 0.5 dB, and `"centre"` within ±0.05 dB of the base.

    `ca_chart` comes from Task 10. If Phase C was skipped, Task 14 adds `ca_chart` itself: the RGB `neutral_detail` scene with R and B planes magnified, with truth = `truth_of` on the CA'd RGB.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_ca.py
def test_ca_no_effect_returns_base():
    cfa, _ = mosaic(SCENES["neutral_detail"](0)[:128, :128], RGGB, NEUTRAL, np.ones(3), None, 0)
    np.testing.assert_array_equal(ca.ca_method(cfa), rust_modes([cfa])[0]["rust_pixel_local"])

def test_aligned_cfa_undoes_planted_ca():
    c = cases.case("ca_chart", 0, None, 256)
    fit = gates_ca.measure(gates_ca.planes_of(c.cfa))
    a = ca.aligned_cfa(c.cfa, fit)
    plain = cases.case("ca_chart_noca", 0, None, 256)   # same scene, ca=None; registered alongside
    outer = c.masks["outer"]
    assert np.abs(a.v - plain.cfa.v)[outer].mean() < 0.5 * np.abs(c.cfa.v - plain.cfa.v)[outer].mean()
```

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_ca.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `ca.py`, register `ca_chart_noca`, and register the idea**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_idea_ca.py -v`
Expected: 2 PASS

- [ ] **Step 5: The climb**

The settings: `apply` in {own, aligned} × `min_shift` in {0.05, 0.1, 0.2}.

**The revision, on a miss:** run pixel-edge's colour estimate (Python
`B_diffusion`) on the aligned mosaic instead of pixel-local's gains.

The T2 real check: report `carrier_energy` on the `windows` and `antenna`
crops (outer frame) against the base. This is informational, not part of
the bar.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/ideas/ca.py experiments/moire/tests/test_idea_ca.py experiments/moire/moire/cases.py experiments/moire/results/ladder.csv
git commit -m "Idea 3: chromatic-aberration-aware gains"
```

### Task 15: Idea 4, spectral inversion (only the live halves)

**Files:**
- Create: `experiments/moire/moire/spectral/lut.py`
- Create: `experiments/moire/moire/ideas/spectral_gain.py`
- Test: `experiments/moire/tests/test_idea_spectral.py`

**Interfaces:**
- Consumes: `solid.hull`, `solid.light_from_neutral`, `sensor`, `baselines.pixel_local_gains`.
- Produces:
  - `@dataclass Lut`, with fields `proj: (64,64,2)`, `mono: (64,64)`, `lo: (64,64)`, `hi: (64,64)`, all over (r, g) in [0,1]², with nearest-feasible projection outside the hull.
    - **A departure from the spec:** the grid is 64², not 256², and is read with bilinear lookup, to keep the build within 1 minute per light.
  - `build_lut(light) -> Lut`: inside the hull, `lo`/`hi` come from `scipy.optimize.linprog` minimising and maximising the mono response over reflectances in [0,1]^31 whose RGB matches the cell's chromaticity at unit R+G+B. `mono = (lo+hi)/2`. Cells outside the hull take their projection's values. Cached with `cache.cached(("lut", light_key), ...)`.
  - `spectral_method(cfa, tone=True, feasible=True) -> np.ndarray`:
    - `feasible`: before forming gains, project each block's smoothed colour (pixel-local's neighbourhood colour) through `lut.proj`;
    - `tone`: each block's target mono value is `(R+G+B)·lut.mono(chroma)` in place of merge 4's weighted sum;
    - otherwise it is pixel-local's gain formula; clip rule last.
  - Registered as `Idea("spectral", spectral_method, home=("patch_chart", "s_red_light"), extra=("tone_error",))`. The bar applies only to the live halves:
    - (a) `tone_error` on `"saturated"` < best base's, with the change on `"neutral"` under 0.001;
    - (b) false detail on `s_red_light` ≤ 0.7 × `pixel_local`'s, and PSNR ≥ `B_diffusion`'s.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_spectral.py
def test_lut_grey_is_merge4_value():
    L = lut.build_lut(sensor.LIGHTS["d65"])
    n = sensor.neutral(sensor.LIGHTS["d65"]); g = n / n.sum()
    assert abs(lut.lookup(L.mono, g[:2]) * n.sum() - merge4_of(n)) < 1e-3
    assert lut.lookup(L.hi, g[:2]) - lut.lookup(L.lo, g[:2]) < 0.05

def test_projection_is_identity_inside_and_lands_on_hull_outside():
    L = lut.build_lut(sensor.LIGHTS["d65"]); h = solid.hull(sensor.LIGHTS["d65"])
    p = lut.lookup(L.proj, np.array([0.98, 0.01]))
    centre = h.points.mean(0)
    assert h.find_simplex(0.99 * p + 0.01 * centre) >= 0 # a hair inside is feasible
    inside = 0.5 * (h.points[0] + centre)
    np.testing.assert_allclose(lut.lookup(L.proj, inside), inside, atol=1 / 64)
```

`merge4_of(n)` applies `baselines._shares` weights to a 4-site block with
those channel values.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_spectral.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `lut.py` (with `lookup(table, rg) -> value`, bilinear) and `spectral_gain.py`, and register it**

Time `build_lut` once. It must finish under 60 s, or cut the grid to 48² and say so in the commit.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_idea_spectral.py -v`
Expected: 2 PASS

- [ ] **Step 5: The climb**

The settings: `(tone, feasible)` over the live combinations × the colour
smoothing sigma in {1.5, 3} blocks, up to 6 settings.

**The revision, on a miss:** for (b), use the interval's lower bound as a
cap on the gain instead of projecting the colour.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/spectral/lut.py experiments/moire/moire/ideas/spectral_gain.py experiments/moire/tests/test_idea_spectral.py experiments/moire/results/ladder.csv
git commit -m "Idea 4: spectral tone and feasible colour via lookup tables"
```

### Task 16: Idea 11, paint-by-numbers

**Files:**
- Create: `experiments/moire/moire/ideas/palette.py`
- Test: `experiments/moire/tests/test_idea_palette.py`

**Interfaces:**
- Consumes: `gates.palette` (k-means helper), `baselines`, `compose.apply_clip_rule`.
- Produces:
  - `fit_palette(cfa, k) -> (K,2)`: log-chroma centres from unclipped blocks with G > 0.02, a 10% subsample, `kmeans2` with seed 0.
  - `coarse_labels(cfa, pal) -> (by,bx) int`: nearest palette entry to each block's chroma, smoothed with sigma 1 block.
  - `refine_labels(cfa, pal, coarse, potts) -> (H,W) int`: only in blocks whose 3×3 neighbourhood holds more than one label. Per site, choose among those ≤ 3 labels, with 3 ICM sweeps. The cost is `(v − L·c_label[pos])²/σ² + potts·(number of 4-neighbours with another label)`, where L comes from the site's own block under that label and σ² from `noise.site_variance`.
  - `palette_method(cfa, k=64, potts=1.0, grad_sigma=2.0) -> np.ndarray`:
    - gain per site from its label's palette colour;
    - times a smooth correction: pixel-local's gain ratio averaged over sigma `grad_sigma` blocks, using **same-label** sites only;
    - on boundary sites, blend the two best labels' gains by a softmax of their costs;
    - clip rule last.
  - Registered as `Idea("palette", palette_method, home=("colour_edges", "text_on_colour", "materials", "zoneplate_colour", "neutral_detail"))`. The bar:
    - colour edges and text on colour ≥ `B_diffusion` + 0.5 dB;
    - zone plate and neutral detail ≥ `rust_pixel_local`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_idea_palette.py
def test_palette_no_effect_returns_base_on_one_colour():
    cfa, _ = mosaic(np.ones((64, 64, 3)) * np.array([0.6, 0.3, 0.1]), RGGB, NEUTRAL, np.ones(3), None, 0)
    np.testing.assert_allclose(palette.palette_method(cfa), merge4_up(cfa), atol=1e-6)

def test_refine_places_boundary_between_photosites():
    cfa, truth_labels = two_material_step(col=33)   # helper: hue step at an odd column
    pal = palette.fit_palette(cfa, 2)
    lab = palette.refine_labels(cfa, pal, palette.coarse_labels(cfa, pal), potts=1.0)
    assert (lab[:, 31] != lab[:, 34]).all()
    assert (lab[:, :32] == lab[0, 0]).mean() > 0.95
```

`two_material_step` goes in `tests/gate_helpers.py`.

- [ ] **Step 2: Run them and check they fail**

Run: `uv run pytest tests/test_idea_palette.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `palette.py` and register it**

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_idea_palette.py -v`
Expected: 2 PASS

- [ ] **Step 5: The climb**

The settings: `potts` in {0.5, 1, 2} × `k` in {the gate's 95% K, double it}.

**The revision, on a miss:** drop the hard labels. Take each site's gain
as the cost-softmax mixture over **all** candidate labels in its 3×3 block
neighbourhood. This is the soft-label variant the spec names for gradients.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/moire/ideas/palette.py experiments/moire/tests/test_idea_palette.py experiments/moire/tests/gate_helpers.py experiments/moire/results/ladder.csv
git commit -m "Idea 11: global palette, local labels"
```

---

## Phase E: Report

### Task 17: Verdicts, sheets for the promoted ideas, and the report section

**Files:**
- Create: `experiments/moire/verdicts.py`
- Modify: `experiments/moire/run_real.py` (a `sheet_pair(idea, base)` entry point)
- Modify: `experiments/moire/REPORT.md` (a new section)
- Test: `experiments/moire/tests/test_verdicts.py`

**Interfaces:**
- Consumes: `results/gates.csv`, `results/ladder.csv`.
- Produces:
  - `verdicts.table() -> list[dict]`: one row per idea, with `idea`, `verdict` (killed at gate / parked at T1 / parked at T2 / promoted), the deciding number, its threshold, and the total seconds spent.
  - `run_real.sheet_pair(idea_name, base="rust_pixel_local")`: writes `results/<crop>_<idea>_pair.png` for the nine crops: two columns, at the same exposure. Promoted ideas only.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_verdicts.py
def test_verdict_from_rows(tmp_path):
    (tmp_path / "gates.csv").write_text("x,palette,0,0.31,0.20,{}\n")
    (tmp_path / "ladder.csv").write_text("t,lights,t1,{},0,glow +0.4 dB,-0.02,0.9,41\nt,lights,t1,{},0,glow +0.6 dB,-0.03,0.9,39\n")
    v = {r["idea"]: r for r in verdicts.table(tmp_path)}
    assert v["palette"]["verdict"] == "killed at gate"
    assert v["lights"]["verdict"] == "parked at T1"
```

`gates.csv`'s columns, set in Task 8, are
`time, idea, alive, value, threshold, detail_json`. The builder makes
Task 8's writer and this reader agree.

- [ ] **Step 2: Run it and check it fails**

Run: `uv run pytest tests/test_verdicts.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `verdicts.py` and `sheet_pair`**

- [ ] **Step 4: Run the test, then produce the table and the sheets**

Run: `uv run pytest tests/test_verdicts.py -v && uv run python verdicts.py`
Expected: PASS, and a markdown table printed. Then run `sheet_pair` for each promoted idea.

- [ ] **Step 5: Write the REPORT.md section**

Add a section headed **New paradigms (Dec 10)**, containing:
- the verdict table;
- one paragraph per idea, saying what decided it;
- the time spent per phase, against the spec's 3-hour target;
- links to the pair sheets;
- the caveats: synthetic spectra and sensor curves, the 64² LUT departure if it was taken, and that idea 8 would need a third named exception in `docs/design.md`.

- [ ] **Step 6: Commit**

```bash
git add experiments/moire/verdicts.py experiments/moire/run_real.py experiments/moire/REPORT.md experiments/moire/tests/test_verdicts.py experiments/moire/results
git commit -m "Report: verdicts on the five new paradigms"
```
