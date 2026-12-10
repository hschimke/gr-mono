# Wider Camera Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert colour DNGs from any 2×2 Bayer camera and from Fujifilm X-Trans cameras, carry list-2 vignetting over, and tell users plainly what to do with raw files that aren't DNG, without changing a single byte of today's Bayer output.

**Architecture:** `CfaImage` stops being 2×2-only. It holds an N×M colour pattern and one black level per pattern position, both anchored at the ActiveArea corner as before. Pixel mode works per pattern position. Pixel-local works on a grid of *cells*: 2×2 for Bayer, with one gain slot per position as today, and 3×3 for X-Trans, with one gain slot per colour. Merge 4 stays Bayer-only. FixVignetteRadial moves from OpcodeList2 to the front of OpcodeList3. The CLI notes non-DNG raw files instead of skipping them silently.

**Tech Stack:** Rust workspace (`grmono` lib, `grmono-cli`), rawler (pinned) for lossless-JPEG decode. No new dependencies.

**Spec:** [`docs/design.md`](../../design.md) (the design this extends) and the **Decisions** section below, which records the evaluation of the new samples (Dec 9, 2026) and the calls made from it.

## Decisions

What the samples showed, with `grmono --preset best` at `ae141e9`:

| Camera (folder) | Files | Raw layout | Today |
|---|---|---|---|
| Leica M (Typ 240) `samples/leica240` | 24 DNG | 2×2 BGGR, lossless JPEG, BlackLevel 0, WhiteLevel 15000, no ActiveArea | all convert, no warnings |
| Canon EOS 5D Mark III `samples/canon5d` | 3 DNG (Adobe DNG Converter) | 2×2 RGGB, BlackLevel 2047/2048 by position | all convert, no warnings |
| same | 13 CR2 (+ .xmp sidecars) | proprietary | silently ignored by the folder scan |
| Fujifilm X100S `samples/x100s` | 9 DNG (Adobe DNG Converter) | 6×6 X-Trans, BlackLevel 1024 (1×1), FixVignetteRadial in OpcodeList2, WarpRectilinear in OpcodeList3 | all refused: "only 2×2 Bayer" |

Calls made:

1. **2×2 Bayer DNGs from any camera are supported.** They already convert. This plan pins them with regression checks and documents them.
2. **X-Trans gets pixel and pixel-local.** Merge 4 is refused for X-Trans with an error that names the fix, never replaced silently: the output name says `merge4`. That includes the default mode and `--preset night`.
3. **X-Trans cells are 3×3, placed so every cell holds 2 red, 5 green and 2 blue.** On the X100S pattern (rows `RGRBGB / GBGGRG / GRGGBG / BGBRGR / GRGGBG / GBGGRG`, as read from the ActiveArea corner), cells that start at the corner hold 3/5/1 or 1/5/3. Cells that start one column in hold 2/5/2. The cell origin is found by trying `(dy, dx)` in `0..3 × 0..3` in row-major order and taking the first one where every cell of the 6×6 repeat holds counts `[2, 5, 2]`. Photosites before the origin or past the last whole cell use the nearest cell, as odd Bayer sizes already do.
4. **Pixel-local's reach is fixed in photosites, not cells:** gain sigma 4 photosites and colour-guide sigma 3 photosites. For Bayer that is exactly today's 2.0 and 1.5 blocks.
5. **List-2 FixVignetteRadial is promoted to the front of OpcodeList3.** It is a gain in normalised coordinates, so it applies the same way to the linear mono image, and putting it first keeps it ahead of any warp, as in the colour pipeline. Every other list-2 opcode is skipped with a per-opcode warning. Lists 1 and 3 keep today's handling.
6. **Proprietary raw files stay out of scope.** Reading their metadata would mean relying on rawler's unstable metadata API, which the design avoided on purpose, and Adobe DNG Converter already bridges the gap. The CLI points users to it.
7. **The red filter and presets are not retuned per camera.** They were tuned on the GR IV. The docs say so.

## Global Constraints

- **Bayer output is byte-identical** to `ae141e9` in every mode (`merge4`, `pixel`, `pixel-local`), for both filters and with and without compression. Two checks enforce it: the synthetic digest test (Task 1) and the real-sample checksums (Task 1, step 1), re-checked at the end of every task that touches `cfa.rs`, `decode.rs` or `mono.rs`.
- The anti-goal stands: only pixel-local looks at neighbouring photosites, and only to set gains.
- Samples are untracked and **absent from worktrees**. Read them from `/Users/henry/sandbox/gr-mc/samples/` and never write there. Write outputs under `target/camera-check/`.
- Every task must pass the CI commands: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo check -p grmono --target wasm32-unknown-unknown --no-default-features`.
- No new crate dependencies.

## Review Focus

1. **An X-Trans folder run with no flags, or with `--preset night`** (both merge 4): every file fails. Each error must say that merge 4 needs a Bayer file and suggest `--mode pixel-local` or `--preset best`. Tested in Task 2.
2. **An X-Trans ActiveArea whose offset isn't a multiple of 6:** colours must stay where CFAPattern puts them from the ActiveArea corner. Tested in Task 2.
3. **X-Trans sizes that leave partial cells** (an active area not a multiple of 3, plus the 1-column cell origin): no panic, no unconverted border, and flat input gives flat output out to the edges. Tested in Task 3.
4. **Other opcodes in list 2** (a DNG Converter file with a GainMap there): one warning per skipped opcode, and the vignette is still promoted. Tested in Task 4.
5. **Mixed folders, like `canon5d`** (CR2 + .xmp + .dng): the DNGs convert, the CR2s get one note, the .xmp files aren't mentioned, and the exit code is success. Tested in Task 5.

---

### Task 1: Generalise `CfaImage` to an N×M pattern (Bayer only, byte-identical)

**Files:**
- Modify: `crates/grmono/src/cfa.rs` (whole file)
- Modify: `crates/grmono/src/decode.rs:194-290` (`cfa_pattern`, `black_levels`)
- Modify: `crates/grmono/src/mono.rs` (field access only; no algorithm change), including its test helper `mosaic`
- Modify: `crates/grmono/src/synth.rs:17-19,59-70,110-125`
- Test: `crates/grmono/tests/convert.rs` (new test `bayer_outputs_are_unchanged`)

**Interfaces:**
- Produces, in `grmono::cfa` (re-exported from the crate root):
  - `pub struct CfaPattern { pub rows: usize, pub cols: usize, pub colors: Vec<Color> }`: row-major, anchored at the ActiveArea corner.
  - `CfaPattern::bayer(p: [[Color; 2]; 2]) -> CfaPattern`
  - `CfaPattern::at(&self, row: usize, col: usize) -> Color` and `CfaPattern::index(&self, row: usize, col: usize) -> usize` (`(row % rows) * cols + col % cols`)
  - `CfaPattern::is_bayer(&self) -> bool` (2×2 with counts `[1, 2, 1]`)
  - `CfaImage { width, height, samples, pattern: CfaPattern, black: Vec<f32> /* one per pattern position */, white, neutral }`
  - `CfaImage::black_at(&self, row: usize, col: usize) -> f32`; `color_at`, `normalised`, `neutral_unit` keep their signatures. `scales()` returns `Vec<f32>`, one per pattern position.
- Produces, in `grmono::synth`: `SynthDng.pattern: CfaPattern`. `SynthDng.black` stays `[[u16; 2]; 2]`, written with BlackLevelRepeatDim 2×2.

- [ ] **Step 1: Record the real-sample baseline on `ae141e9`, before any edit**

```bash
S=/Users/henry/sandbox/gr-mc/samples; B=target/camera-check/before
cargo build --release -p grmono-cli
for d in "$S" "$S/leica240" "$S/canon5d"; do for m in merge4 pixel pixel-local; do
  target/release/grmono --mode $m --uncompressed --out-dir "$B/$m/$(basename $d)" "$d"
  target/release/grmono --mode $m --filter red --out-dir "$B/$m-red-ljpeg/$(basename $d)" "$d"
done; done
(cd "$B" && find . -name '*.dng' -print0 | xargs -0 shasum) | sort -k2 > target/camera-check/before.sha
wc -l target/camera-check/before.sha
```
Expected: one line per output. That is 6 runs over each of the three folders: the GR files at the top level, 24 Leica and 3 Canon. No `failed` counts above 0.

- [ ] **Step 2: Write the characterisation test `bayer_outputs_are_unchanged`**

Add a test-local 64-bit FNV-1a function over the output bytes. Cover these scenes on `SynthDng::new(40, 36)`: a smooth colour gradient (`level = 0.05 + 0.9 * (r + c) as f64 / 76.0`, scaled per colour by `[1.0, 0.6, 0.3]`), a red patch with a hard edge at column 20, and a blown area (level 1.4 for rows < 6). Run each scene through each mode, with weights `NONE` and `RED` and `Compression::None`, plus one odd-offset case (`active_area = [3, 1, 33, 39]`). Assert `digests == EXPECTED`, with `const EXPECTED: [u64; N] = [0; N];` to start.

- [ ] **Step 3: Run it to get the digests, and pin them**

Run: `cargo test -p grmono --test convert bayer_outputs_are_unchanged`
Expected: FAIL, printing the actual digests. Paste them into `EXPECTED`, then re-run: PASS.

- [ ] **Step 4: Commit the characterisation test on its own**

```bash
git add crates/grmono/tests/convert.rs
git commit -m "Pin Bayer output with synthetic digests before generalising the CFA"
```

- [ ] **Step 5: Implement `CfaPattern` and the per-position black levels**

`validate()` accepts only `pattern.is_bayer()` in this task, with today's error text. In `decode.rs`, `cfa_pattern` reads CFARepeatPatternDim (default 2×2) into a `CfaPattern` and still refuses anything that isn't 2×2 with today's message. `black_levels` expands BlackLevel to `rows * cols` values: position `(r, c)` takes `levels[(r % br) * bc + c % bc]`. It returns `Unsupported` unless `br` divides `rows` and `bc` divides `cols`. BlackLevelDeltaH/V are averaged by `col % cols` and `row % rows`, which for 2×2 is exactly today's per-parity average. In `mono.rs`, swap `cfa.pattern[r][c]` for `cfa.pattern.at(r, c)` and `cfa.black[r][c]` for `cfa.black_at(r, c)`, or index by `pattern.index`. Keep every expression's operand order, so float results don't change.

- [ ] **Step 6: Run everything, and compare real outputs with the baseline**

Run: `cargo test --workspace`. Expected: PASS, including `bayer_outputs_are_unchanged`.
Then re-run Step 1's loop with `B=target/camera-check/after` into `after.sha`, and run `diff target/camera-check/before.sha target/camera-check/after.sha`.
Expected: no output.

- [ ] **Step 7: Run the CI checks and commit**

```bash
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo check -p grmono --target wasm32-unknown-unknown --no-default-features
git add crates/grmono/src
git commit -m "Hold the CFA as an N×M pattern with a black level per position"
```

---

### Task 2: Accept X-Trans; pixel mode works on it, merge 4 refuses it

**Files:**
- Modify: `crates/grmono/src/cfa.rs` (`validate`, new `Cells`)
- Modify: `crates/grmono/src/decode.rs` (`cfa_pattern` accepts 6×6)
- Modify: `crates/grmono/src/mono.rs` (`pixel` per pattern position)
- Modify: `crates/grmono/src/lib.rs:263-285` (`convert` mode check)
- Modify: `crates/grmono/src/synth.rs` (`SynthDng::xtrans`)
- Test: `crates/grmono/tests/convert.rs`

**Interfaces:**
- Consumes: `CfaPattern`, `CfaImage::black_at` (Task 1).
- Produces:
  - `pub struct Cells { pub size: usize, pub origin: [usize; 2], pub slots: usize }`, where `origin` is `[row, col]`.
  - `CfaImage::cells(&self) -> Cells`. For Bayer: `{ size: 2, origin: [0, 0], slots: 4 }`. For X-Trans: `{ size: 3, origin: <Decision 3>, slots: 3 }`.
  - `CfaImage::slot_at(&self, row: usize, col: usize) -> usize`. For Bayer: `(row % 2) * 2 + col % 2`. For X-Trans: `color_at(row, col).index()`.
  - `CfaPattern::XTRANS_X100S: [[Color; 6]; 6]`: the pattern in Decision 3, for tests.
  - `SynthDng::xtrans(width: u32, height: u32) -> SynthDng`: like `new`, with that pattern and `black: [[1024; 2]; 2]`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn xtrans_flat_grey_is_flat_in_pixel_mode() {
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, _| 0.18).to_bytes();
    let out = convert(&dng, &opts(Mode::Pixel)).unwrap();
    assert_eq!((out.width, out.height), (38, 36));
    assert_flat(&read(&out.dng).1, 0.18, 5e-4);
}

#[test]
fn xtrans_phase_is_read_from_the_active_area_corner() {
    let mut s = SynthDng::xtrans(44, 41);
    s.active_area = [1, 4, 41, 44];           // offsets 1 and 4: not multiples of 6
    s.fill(|_, _, c| if c == Color::Red { 0.5 } else { 0.0 });
    let out = convert(&s.to_bytes(), &Options { mode: Mode::Pixel, weights: Weights { r: 1.0, g: 0.0, b: 0.0 }, ..Options::default() }).unwrap();
    let px = read(&out.dng).1;
    for r in 0..40 { for c in 0..40 {
        let red = s.color_at(r as u32 + 1, c as u32 + 4) == Color::Red;
        assert_eq!(px[r * 40 + c] > 0.1, red, "({r},{c})");
    }}
}

#[test]
fn merge4_refuses_xtrans_and_names_the_fix() {
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, _| 0.18).to_bytes();
    let err = convert(&dng, &opts(Mode::Merge4)).unwrap_err().to_string();
    assert!(err.contains("X-Trans") && err.contains("pixel-local"), "{err}");
}

#[test]
fn black_repeat_that_does_not_divide_the_pattern_is_unsupported() // 6×6 CFA, BlackLevelRepeatDim 4×4 → Err(Error::Unsupported(_)), no panic
```
Add a unit test in `cfa.rs`, `xtrans_cells_start_one_column_in`: `cells()` on the X100S pattern gives `{ size: 3, origin: [0, 1], slots: 3 }`, and `slot_at` gives the colour index.

- [ ] **Step 2: Run them to check they fail**

Run: `cargo test -p grmono xtrans`
Expected: FAIL. `SynthDng::xtrans` doesn't exist yet.

- [ ] **Step 3: Implement**

- `validate`: accept Bayer, or a 6×6 pattern for which Decision 3 finds an origin. Otherwise return `Unsupported("CFA repeat pattern {rows}×{cols} is neither 2×2 Bayer nor X-Trans")`.
- `decode::cfa_pattern`: read `rows * cols` values for dims up to 6×6.
- `mono::pixel`: build `coef` and `range` per pattern position, then index them with `pattern.index(y, x)`. For Bayer, keep the arithmetic exactly as today.
- `convert`: if the mode is `Merge4` and the pattern isn't Bayer, return `Error::InvalidOptions("merge4 needs a 2×2 Bayer file and this one is X-Trans; use --mode pixel-local (or --preset best)")`. Return the same kind of error for `PixelLocal` until Task 3, with the text `"pixel-local does not support X-Trans yet"`.

- [ ] **Step 4: Run the tests, then the Bayer checks**

Run: `cargo test --workspace`. Expected: PASS.
Re-run Task 1 Step 6's comparison. Expected: no differences.

- [ ] **Step 5: Try a real X-Trans file**

```bash
cargo build --release -p grmono-cli
target/release/grmono --mode pixel --uncompressed --out-dir target/camera-check/x100s /Users/henry/sandbox/gr-mc/samples/x100s
```
Expected: `9 converted, 0 skipped, 0 failed`. Each file prints one warning, about OpcodeList2 being skipped; Task 4 removes it. If rawler instead reports a size or `cpp` mismatch, stop and report it: rawler decodes X-Trans DNGs differently from Bayer, and the plan needs revisiting.

- [ ] **Step 6: Run the CI checks and commit**

```bash
git add crates/grmono
git commit -m "Accept X-Trans DNGs in pixel mode; merge 4 refuses them with a hint"
```

---

### Task 3: Pixel-local on cells (Bayer 2×2 slots, X-Trans 3×3 colour slots)

**Files:**
- Modify: `crates/grmono/src/mono.rs:138-417` (`pixel_local` and its constants)
- Modify: `crates/grmono/src/lib.rs` (remove the Task 2 pixel-local refusal)
- Test: `crates/grmono/tests/convert.rs`, plus `mono.rs` unit tests

**Interfaces:**
- Consumes: `CfaImage::cells`, `CfaImage::slot_at`, `CfaPattern::index` (Tasks 1–2).
- Produces: `pub fn pixel_local(cfa: &CfaImage, weights: Weights) -> MonoImage`, with the same signature. It dispatches on `cells().slots` to a private `fn pixel_local_cells<const S: usize>(cfa: &CfaImage, weights: Weights, cells: Cells) -> MonoImage` (S = 4 or 3).
- Replaces `pub const LOCAL_GAIN_SIGMA` with `pub const LOCAL_GAIN_REACH: f32 = 4.0` (in photosites), and `COLOUR_GUIDE_SIGMA` with `COLOUR_GUIDE_REACH: f32 = 3.0` (in photosites). Per-cell sigma is `REACH / cells.size as f32`.

The algorithm is today's, with "block" read as "cell" and "position" as "slot". These are the changes, and the Bayer path must reduce to today's arithmetic exactly:
- A cell's slot value `v_s` is the sum of its slot's normalised photosites divided by their count. For Bayer each slot holds one site, so the value is unchanged.
- A cell's merge value is `m = Σ_sites share · v_site`, summed in row-major site order. Each site's share is `(w_c / count_c) / (sum · m_white)`, where `count_c` is the number of colour-c sites in the cell. Keep exactly that grouping: for Bayer green it is today's `(w_g / 2.0) / (sum * m_white)`.
- A cell is clipped if any of its sites is at white or above.
- Slot `s` has the white-balance gain `max(n) / n[colour of slot s]`. For X-Trans that colour is `s` itself.
- Pass 3: the cell for a site is `((r.saturating_sub(oy)) / size).min(ch - 1)` (and the same for columns), and its slot comes from `slot_at`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn xtrans_pixel_local_has_no_grid_on_flat_colour() {
    // A saturated orange: pixel mode shows the pattern, pixel-local doesn't.
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, c| [0.6, 0.25, 0.05][c.index()]).to_bytes();
    let px = read(&convert(&dng, &opts(Mode::PixelLocal)).unwrap().dng).1;
    let mean = px.iter().sum::<f64>() / px.len() as f64;
    assert_flat(&px, mean, 2e-3);
    let grid = read(&convert(&dng, &opts(Mode::Pixel)).unwrap().dng).1;
    assert!(grid.iter().any(|p| (p - mean).abs() > 0.05));
}

#[test]
fn xtrans_pixel_local_reaches_partial_cells_at_every_edge() {
    // 37×35 active area: partial cells on the right and bottom, and a 1-column strip left of the cell origin.
    let dng = SynthDng::xtrans(41, 39).fill(|_, _, _| 0.18).to_bytes();
    let out = convert(&dng, &opts(Mode::PixelLocal)).unwrap();
    assert_eq!((out.width, out.height), (37, 35));
    assert_flat(&read(&out.dng).1, 0.18, 5e-4);
}

#[test]
fn xtrans_pixel_local_matches_pixel_on_neutral_tones() // gradient grey scene: |pl − pixel| ≤ 5e-4 everywhere
```

- [ ] **Step 2: Run them to check they fail**

Run: `cargo test -p grmono xtrans_pixel_local`
Expected: FAIL with "pixel-local does not support X-Trans yet".

- [ ] **Step 3: Implement `pixel_local_cells<S>` as described above, and remove the refusal**

- [ ] **Step 4: Run the tests and the Bayer checks**

Run: `cargo test --workspace`. Expected: PASS, including `bayer_outputs_are_unchanged`.
Re-run Task 1 Step 6's comparison. Expected: no differences.

- [ ] **Step 5: Check the real X-Trans output by eye**

```bash
target/release/grmono --preset best --out-dir target/camera-check/x100s-best /Users/henry/sandbox/gr-mc/samples/x100s
for f in target/camera-check/x100s-best/*.dng; do sips -s format png "$f" --out "${f%.dng}.png" >/dev/null; done
```
Expected: 9 converted, and every PNG renders. Open two of them at 100% on a saturated area, and compare with `--mode pixel` on the same file. Pixel shows the X-Trans pattern; pixel-local must not. Report what you see, with crops.

- [ ] **Step 6: Run the CI checks and commit**

```bash
git add crates/grmono
git commit -m "Pixel-local on cells: 3×3 colour cells for X-Trans, unchanged Bayer"
```

---

### Task 4: Promote list-2 FixVignetteRadial into OpcodeList3

**Files:**
- Modify: `crates/grmono/src/opcodes.rs` (new `promote_list2`)
- Modify: `crates/grmono/src/encode.rs:141-170`
- Modify: `crates/grmono/src/lib.rs` (`Warning::OpcodeListSkipped` doc: lists 1 or 3)
- Test: `crates/grmono/src/opcodes.rs`, `crates/grmono/src/encode.rs` (update `rewrites_opcode_list_3_and_drops_lists_1_and_2`)

**Interfaces:**
- Produces: `pub fn promote_list2(input: &[u8]) -> Result<(Vec<Opcode>, Vec<Warning>), Error>`. It keeps `FixVignetteRadial` and returns `Warning::OpcodeSkipped { list: 2, .. }` for everything else.
- The encoder writes OpcodeList3 as `promote_list2(list2) ++ rewrite_list3(list3)` whenever the result isn't empty. That needs DNGBackwardVersion 1.3, as today. A list 2 that won't parse gives `OpcodeListSkipped { list: 2, count: 0 }`.

- [ ] **Step 1: Write the failing tests**

- `promotes_vignette_from_list_2_ahead_of_list_3`: input list 2 = [FixVignetteRadial k=(0.1,0,0,0,0), centre (0.5,0.5)], list 3 = [WarpRectilinear (3 planes)]. The output list 3 parses as `[FixVignetteRadial{same k, centre}, WarpRectilinear{green plane}]`. There is no OpcodeList2 tag and no warnings.
- `other_list_2_opcodes_are_skipped_one_by_one`: list 2 = [GainMap, FixVignetteRadial]. The output list 3 = [FixVignetteRadial], with warnings `[OpcodeSkipped { list: 2, id: id::GAIN_MAP, .. }]`.
- Update `rewrites_opcode_list_3_and_drops_lists_1_and_2` so it expects list 1 to be skipped and list 2's vignette to be promoted.

- [ ] **Step 2: Run them to check they fail**

Run: `cargo test -p grmono opcode`
Expected: FAIL. `promote_list2` doesn't exist yet.

- [ ] **Step 3: Implement `promote_list2` and the encoder change**

- [ ] **Step 4: Run the tests and the Bayer checks, then the real X100S files**

Run: `cargo test --workspace`. Then re-run Task 1 Step 6's comparison. Expected: no differences, because no GR, Leica or Canon sample carries an opcode list.
Run: `target/release/grmono --preset best --overwrite --out-dir target/camera-check/x100s-best /Users/henry/sandbox/gr-mc/samples/x100s`
Expected: 9 converted with **no** warnings, and `cargo run -p grmono --example inspect -- target/camera-check/x100s-best/DSCF0030_mono-pixel-local.dng` lists `OpcodeList3  FixVignetteRadial, WarpRectilinear`.

- [ ] **Step 5: Run the CI checks and commit**

```bash
git add crates/grmono
git commit -m "Carry list-2 vignetting into OpcodeList3 instead of dropping it"
```

---

### Task 5: Say what happens to raw files that aren't DNG

**Files:**
- Modify: `crates/grmono-cli/src/main.rs:186-222` (`collect`), `:240-250` (the `NotDng` message), `:311-360` (`main` prints notes)
- Test: `crates/grmono-cli/tests/cli.rs`

**Interfaces:**
- Produces: `const RAW_EXTENSIONS: &[&str] = &["3fr","arw","cr2","cr3","crw","dcr","erf","fff","iiq","k25","kdc","mef","mos","mrw","nef","nrw","orf","pef","raf","raw","rw2","rwl","sr2","srf","srw","x3f"];` (compared case-insensitively).
- `collect` also returns notes as `Vec<String>`, one per scanned folder that holds such files:
  `"{dir}: {n} raw file{s} not in DNG format left alone ({EXT, EXT}); convert them to DNG first, for example with Adobe DNG Converter"`. Notes go to stderr, prefixed `note: `. They are not counted as skipped or failed.
- An input file that converts with `Error::NotDng` reports: `"not a DNG file; convert it to DNG first, for example with Adobe DNG Converter"`.

- [ ] **Step 1: Write the failing tests**

- `raw_files_that_are_not_dng_get_one_note_per_folder`: a folder with `a.dng` (colour), `b.CR2`, `c.cr2`, `b.xmp` and `d.RAF`. Expect exit success, `1 converted, 0 skipped, 0 failed`, a log containing `3 raw files not in DNG format left alone (CR2, RAF)`, and no mention of `xmp`.
- `a_non_dng_file_named_directly_says_how_to_convert_it`: pass a TIFF without DNGVersion, named `x.CR2`. Expect failure, with `convert it to DNG first` in the log.

- [ ] **Step 2: Run them to check they fail**

Run: `cargo test -p grmono-cli raw_files_that_are_not_dng a_non_dng_file`
Expected: FAIL, because the note is missing.

- [ ] **Step 3: Implement**

List the extensions upper-cased, deduplicated and sorted in the note.

- [ ] **Step 4: Run the tests, then the real folder**

Run: `cargo test --workspace`, then `target/release/grmono --out-dir target/camera-check/canon /Users/henry/sandbox/gr-mc/samples/canon5d`.
Expected: `note: …canon5d: 13 raw files not in DNG format left alone (CR2); …` and `3 converted, 0 skipped, 0 failed`.

- [ ] **Step 5: Run the CI checks and commit**

```bash
git add crates/grmono-cli
git commit -m "Note raw files that aren't DNG instead of ignoring them silently"
```

---

### Task 6: Document the supported cameras and record what was verified

**Files:**
- Modify: `README.md` (opening paragraph; new "Cameras" section after "Use")
- Modify: `docs/design.md` (Non-goals line "Other cameras or raw formats…"; new implementation note "Wider camera support"; new "Verified on real files (other cameras)" subsection)
- Modify: `crates/grmono/src/lib.rs:1-2`, `crates/grmono/src/cfa.rs` (module docs)

- [ ] **Step 1: Run the full real-sample check one last time**

Re-run Task 1 Step 6's comparison, which must show no differences. Then convert `x100s` in `pixel` and `pixel-local` with and without `--filter red`, and record the counts, warnings and timings.

- [ ] **Step 2: Write the docs**

- **README "Cameras":** a table listing GR IV (all modes); Leica M (Typ 240) and Canon EOS 5D Mark III via DNG Converter (all modes, verified); Fujifilm X100S via DNG Converter (pixel and pixel-local; merge 4 refused, so `--preset night` is too). Add a line saying any other 2×2 Bayer DNG should work, other raw formats must be converted to DNG first, and the red filter and presets were tuned on the GR IV. Change the opening line to say the tool previews a Monochrome from GR IV files, and turns other cameras' colour DNGs into mono raw files the same way.
- **design.md:** change the non-goal to "Proprietary raw formats: convert to DNG first". The implementation note covers Decisions 2–6. The verification subsection holds the per-camera results from Step 1 and the Task 3 by-eye check.

- [ ] **Step 3: Run the CI checks and commit**

```bash
git add README.md docs/design.md crates/grmono/src
git commit -m "Document supported cameras and the X-Trans and opcode decisions"
```
