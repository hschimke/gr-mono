# GR IV raw-to-mono converter — design

Dec 7, 2026 · Henry Schimke

> This is the design the implementation follows. Where the implementation
> departs from it, the departure is listed in
> [Implementation notes](#implementation-notes) at the end.

## Intent

A Rust command-line tool that turns colour Ricoh GR IV DNGs into monochrome
DNGs without ever demosaicing. The purpose is to preview how a GR IV
Monochrome would render the user's own shots before buying one.

The Monochrome uses the same 26MP sensor and 28mm-equivalent lens as the
GR IV, minus the colour filter array. So the GR IV's raw photosites are the
closest available stand-in for what the Monochrome records. The output is a
mono raw file, edited the way a real Monochrome file would be.

## Goals, non-goals, anti-goals

Goals

- Two conversion modes, both without demosaicing:
  - **Merge 4**: one grey pixel per 2×2 block, 26MP → about 6.5MP, clean
    tones, no filter grid.
  - **Pixel by pixel**: one grey pixel per photosite at full 26MP; maximum
    detail, with a filter grid on saturated colours.
  - **Pixel with local gains** (added later, see
    [below](#pixel-with-local-gains)): full 26MP with no filter grid. The
    one mode that looks at neighbouring photosites.
  - **Pixel with edge-aware colour** (experimental, added Dec 9, 2026, see
    [below](#pixel-with-edge-aware-colour-experimental)): like pixel with
    local gains, but the colour follows hue edges.
  - **Round-2 experimental modes** (`pixel-mdl`, `pixel-photon`,
    `pixel-hdr`, added Dec 10, 2026, see
    [below](#round-2-experimental-modes-dec-10-2026)): three opt-in
    extensions on top of `pixel-edge` from the second paradigm round.
- An optional red-filter setting that imitates the Monochrome's built-in red
  filter.
- Output is a linear monochrome DNG that opens in the user's raw editor.
- Converts single files or a whole folder.

Non-goals (v1)

- Any colour output.
- Proprietary raw formats: convert to DNG first. (Other cameras' DNGs are
  supported since Dec 9, 2026: see
  [Wider camera support](#wider-camera-support-dec-9-2026).)
- A GUI.
- Recreating Ricoh's Solid and Grainy JPEG looks.
- An exact spectral match to the Monochrome sensor.

Anti-goals (failure even if it runs)

- Any interpolation between neighbouring photosites. That is demosaicing by
  another name. The modes opted into by name below are deliberate
  exceptions. In pixel with local gains, neighbours set a smooth gain for
  each photosite, but never its value or detail. In pixel with edge-aware
  colour (`pixel-edge`, experimental) and `pixel-mdl` (experimental) they
  set a sharper gain, and at the few sites whose own channel is too weak to
  trust they set the value itself. `pixel-photon` (experimental) extends
  that weak-channel completion smoothly across noisy sites via a
  Gamma–Poisson posterior in estimated electron counts (which acts as light
  noise reduction in shadows while leaving clean frames unchanged).
  `pixel-hdr` (experimental) replaces the 2×2 `merge4` clip fallback on
  partially clipped blocks with companion-channel highlight reconstruction.
- Baked-in processing: gamma, sharpening, noise reduction or tone curves.
  The output must stay a raw, linear file.
- Modifying or overwriting the original DNGs.

## Constraints

- Input: GR IV DNGs with a 2×2 Bayer filter array. Read the layout from the
  file's CFAPattern tag rather than assuming RGGB.
- Metadata to honour from the input: BlackLevel (per channel), WhiteLevel,
  LinearizationTable if present, AsShotNeutral (white balance), ActiveArea,
  DefaultCropOrigin/Size, EXIF.
- No demosaic: every output value comes only from photosites in its own pixel
  (pixel by pixel) or its own 2×2 block (merge 4). Pixel with local gains
  relaxes this for its gains only.
- Output: DNG with PhotometricInterpretation = LinearRaw (34892),
  SamplesPerPixel = 1, 16-bit unsigned. A monochrome DNG needs no ColorMatrix
  (the spec requires it only for colour files).
- Originals are read-only: output goes to a new file.
- Language and libraries: Rust. rawler (dnglab) to decode; the pure-Rust dng
  crate to write. rawler's API is not yet stable, so pin its exact version.
  Its LGPL-2.1 licence is fine for an open-source project. A closed-source
  binary or web app that bundles it statically would carry relinking
  obligations.

Target editors: Lightroom is the main one; Apple Photos is a nice-to-have. A
file Lightroom rejects is a failure. A file only Photos rejects is a known gap.

## Approaches

The Rust command-line tool was picked: the user writes Rust, and it gives one
fast program that handles a whole folder.

| Approach | How | Trade-off |
|---|---|---|
| Rust CLI (picked) | rawler decodes, maths in plain Rust, dng crate writes the mono DNG | One fast binary, batch-friendly; rawler's API is unstable, so pin it |
| Python script | rawpy (LibRaw) + numpy, DNG written with tifffile and hand-set tags | Quickest to tweak; slower, needs Python, DNG tags fiddly to get right |
| Existing tools | dcraw "document mode" (-d) | No code; outputs TIFF rather than a mono raw, no merge 4, no red filter |

## Architecture

The project is a Cargo workspace with the conversion in a library crate and
everything file-related in a separate CLI crate. That way the library can
later be compiled to WebAssembly and run in a browser.

| Crate | Owns | Depends on |
|---|---|---|
| `grmono` (lib) | Decode DNG bytes, convert, encode mono DNG bytes | rawler, dng |
| `grmono-cli` (binary `grmono`) | Arguments, files and folders, naming, overwrite rules, printing warnings and errors | grmono, clap |

Library rules (design calls, check these):

- Bytes in, bytes out: one entry point shaped like
  `convert(input: &[u8], opts: &Options) -> Result<Converted, Error>`.
  `Converted` holds the DNG bytes plus a list of warnings. No paths, no
  `std::fs`, no printing. The DNG writer targets an in-memory
  `Cursor<Vec<u8>>`.
- The conversion maths lives in its own module and works on a plain CFA
  buffer type (samples, pattern, black levels by 2×2 position, white level,
  white balance). It knows nothing about the decoder.
- The decoder sits behind a default-on `rawler` feature, so the maths and the
  writer build for WebAssembly even if rawler can't. rawler also brings
  decoders for many proprietary formats that a DNG-only tool doesn't need. If
  step 0 shows GR IV DNGs use a compression the dng crate's reader can
  handle, a dng-crate decoder replaces rawler and the whole library builds for
  WebAssembly.
- No threads required. Parallel processing via rayon sits behind an optional
  `parallel` feature: on for the CLI, off for WebAssembly.
- Warnings (such as skipped opcodes) come back as data; the CLI decides how
  to show them.
- CI runs
  `cargo check -p grmono --target wasm32-unknown-unknown --no-default-features`
  from day one, so a dependency that breaks WebAssembly shows up immediately.

Not in v1: wasm-bindgen bindings and a web page.

## Design

Every output value is a weighted sum of photosites from its own pixel or 2×2
block, written as a linear 16-bit mono DNG. White in both modes is the point
where a neutral grey's first channel clips.

### Normalise

For each photosite at (row, col), with black level *b* indexed by its 2×2
position (row % 2, col % 2) and white level *W* (after any
LinearizationTable lookup). Index by position, not by colour, because the two
greens can have different black levels.

    v = (raw − b_c) / (W − b_c)

Negative values (noise below black) are kept, not clamped, until the write
step.

**CFA phase.** The spec says outright that BlackLevel's repeating pattern
starts at the ActiveArea corner. Decoders such as rawspeed treat CFAPattern
as starting at the full image's corner instead. So if ActiveArea's top or
left offset is odd, the colour pattern must be shifted by one, or red and
blue silently swap. Check whether rawler already does this shift, and cover
it with a test that uses an odd offset. Step 0 shows whether the GR IV's
offset is odd at all.

### Channel weights

Weights w_R, w_G, w_B describe the filter in front of the lens. No filter =
1, 1, 1. The red-filter preset and custom weights change them. The red
preset's values are a starting guess, to be tuned by eye against Monochrome
samples.

### Merge 4

Each 2×2 block aligned to the CFA pattern becomes one pixel. The two greens
are averaged, so each colour counts once. A pixel with no filter sees roughly
the sum of the red, green and blue filter bands.

    m = (w_R·r + w_G·(g1 + g2)/2 + w_B·b) / (w_R + w_G + w_B)

No white-balance gains are applied, so the colour of the light shifts tones
the way it would on a bare mono sensor (tungsten light brightens reds).
AsShotNeutral (n_c) is used only to set the white point. That point is the
value m takes on a neutral grey at the moment its first channel clips:

    n̂_c     = n_c / max_k n_k
    m_white = (w_R·n̂_R + w_G·n̂_G + w_B·n̂_B) / (w_R + w_G + w_B)
    out     = min(1, m / m_white)

A neutral highlight reaches white exactly when the camera's first channel
clips, with no jump and no soft shoulder in the top stop. A coloured
highlight where only one channel clipped comes out a little too dark, which
is acceptable for a preview.

Output size is half the active area in each dimension (rounded down), and the
default crop is halved to match.

### Pixel by pixel

Each photosite becomes one pixel. It is scaled by its channel's
white-balance gain, so a neutral grey reads the same on R, G and B sites.
That gain is the best single-sample estimate of what an unfiltered pixel
would have recorded. With AsShotNeutral values n_c:

    g_c = max_k n_k / n_c
    p   = min(1, w_c · g_c · v)

Every gain is at least 1, and clamping at 1 puts white where a neutral grey's
first channel clips, the same white point as merge 4. Blown highlights come
out flat white on every site, so pulling Highlights down in Lightroom shows
no checkerboard. The extra red and blue data above that point is discarded.

Because the gains come from the in-camera white balance, the camera's WB
setting changes tones in this mode but not in merge 4. A badly wrong WB
preset gives wrong gains, and neutrals then show a grid. A later
`--wb daylight` option could derive gains from the file's colour matrix
instead.

Saturated colours still show the filter grid, which is expected. With a
filter preset, the grid covers every tone, neutrals included: under the red
preset the green and blue sites go nearly black, turning greys into a screen
of bright dots. The CLI prints a prominent warning recommending merge 4 when
a filter is combined with pixel mode.

### Pixel with local gains

Added after the first real samples (Dec 8, 2026). Pixel mode's grid can't be
removed from a single photosite. Each site saw only one colour, so the gain
that turns it into a mono value depends on the colour of that spot, which a
single sample can't reveal. Any fixed gain per channel, including one fitted
to the whole image, is just a white balance: it cleans up one colour and
leaves the grid on every other. Removing the grid needs to know the local
colour, which only the neighbours can supply.

This mode uses them for that and nothing else. It assumes colour changes
more slowly across the frame than brightness does, as demosaicing does.

1. On the 2×2 block grid, compute merge 4 before its clamp, `m`, and each
   position's normalised value `v_p`. Leave out any block with a clipped
   photosite from everything below, so blown highlights don't pull on their
   surroundings.
2. Each block's colour is `ln((v_p + f) / (m + f))` for its four
   positions, with `f` = 0.002 so near-black blocks, whose colour is mostly
   noise, read as neutral.
3. Each position's gain is `k_p = Σ w·m / Σ w·v_p` over a Gaussian
   neighbourhood of sigma 2 blocks (4 photosites), where each neighbour's
   weight also falls with how far its colour is from this block's
   (Gaussian, sigma 0.3 in log ratio). The block is compared by its own
   colour, its neighbours by theirs smoothed over 1.5 blocks. The block
   itself is left out of the sums: neighbours set its gain, its photosites
   only supply values. Where `Σ w·v_p` is near zero (about 2⁻¹² of the
   range) the gain fades to the camera's white-balance gain rather than
   dividing noise by noise.
4. Every photosite becomes `p = min(1, k_p · v)`. Two cases use the block's
   merge 4 value instead, which comes from its own four photosites only. A
   block with a clipped photosite has lost its colour, so all four of its
   sites take it. A site whose gain is more than 4 times its white-balance
   gain saw almost none of the light, so its value is mostly noise: it
   fades to merge 4 by 8 times.

In an area of even colour every site reads merge 4's value, so the grid is
gone and tones match merge 4, filter presets included. Unlike pixel mode, a
red filter doesn't turn greys into dots, and the camera's white-balance
setting doesn't change tones. Fine detail still comes from each photosite on
its own.

The sigma is a single setting between two extremes. At zero it gives merge 4
at double size: no grid, but also no extra detail. Stretched to the whole
frame it becomes one gain per channel, and the grid is back. 2 blocks worked
best on real files. 8 blocks left visible grid along colour edges.

**Colour-aware gains** (Dec 9, 2026). The first version smoothed `m` and
`v_p` with a plain Gaussian, `k_p = G(m) / G(v_p)`. That is a
brightness-weighted average of colour, so a dark block next to a bright one
of another colour took the bright side's gains: a dotted fringe along
colour edges, such as dark red leaves against sunlit jeans, and a heavy
grid in the coloured glow around lights at night. Weighting neighbours by
colour fixes it. Three choices, each tried the other way first:

- **The block is left out of its own gain.** With it in, a block whose fine
  detail makes it look slightly off-colour leans on its own values, and its
  detail normalises itself away: only 54–78% of the finest-scale detail
  survived on real files.
- **Neighbours are compared at a coarser scale than detail**, and the block
  itself by its own colour. Comparing both at the block scale lets fine
  detail read as colour: 28–66% of it survived. Comparing both smoothed by
  brightness lets a bright area set the colour of the dark blocks beside it,
  and the fringe stays on hard edges.
- **The colour tolerance is loose (0.3).** At 0.15 the grid falls further,
  but noise and detail read as colour and 10–45% of the finest-scale detail
  goes.

A fade towards merge 4 for whole blocks that straddle a colour edge was
tried as well and rejected: inside one block, a colour edge can't be told
from real detail a photosite or two wide, and it took 30–65% of the
finest-scale detail with it.

Known limits:

- **Fast colour changes**, such as the coloured glow right around a light,
  keep a faint grid: the gains can't follow colour that changes within a few
  photosites. Colour-aware gains cut it a lot but not to nothing.
- **A block that straddles a colour edge** has photosites of two colours,
  which no gain fits. Along such an edge one row of blocks can keep a faint
  grid.
- **Weak channels are amplified**: blue sites on a deep red object get a
  large gain, and their noise with it, up to 4 times their white-balance
  gain, past which they fade to merge 4.
- **The frame edge** is smoothed from one side only, so along a strong colour
  gradient the outermost 6 blocks drift slightly from merge 4's tone. Most of
  that margin is outside the DefaultCrop.

Measured on five GR IV samples (3 daylight, 1 night, 1 in between).
"Grid" is the spatially consistent difference within each 2×2 block, as a
percentage of brightness.

| | Pixel | Pixel with local gains | DCB demosaic, for reference |
|---|---|---|---|
| R0000486 (daylight) | 16.3% | 0.04% | 0.23% |
| R0000491 (daylight) | 17.7% | 0.07% | 0.30% |
| R0000497 | 6.4% | 0.24% | 1.14% |
| R0000508 (night) | 13.0% | 0.27% | 1.41% |
| R0000523 | 6.6% | 0.28% | 1.18% |

By eye it is sharper than merge 4: the number plate in R0000508 reads
clearly, while merge 4 blurs one digit. A conversion took about 1.1 s per
file on the release build; with colour-aware gains it takes about 1.7 s.

**Colour-aware gains, measured on 23 GR IV samples** (Dec 9, 2026). The
grid above is averaged over the frame, and real detail dominates such an
average: by that measure the first version already scored below a
demosaic. What remained was local, along colour edges and around lights.
So this measure is local: the sign-consistent 2×2 pattern over 9×9 blocks,
as a share of brightness, minus the same for an AHD demosaic of the same
frame. A "hotspot" is a block where that excess is over 3%.

- **Hotspots fell on every frame**, by 2× to 25×: for example 0.084% →
  0.019% of blocks on R0000500 (the shirt and bush), 0.243% → 0.050% on
  R0000508 (night), 1.78% → 0.78% on R0000354, the worst frame either way.
  The 99.9th percentile of the excess fell from 1.6–8.8% to 1.4–4.9%.
- **Fine detail**: within-block energy, where the first version showed no
  grid, is 98–105% of before on most daylight frames. It is lower (55–85%)
  on frames that had a lot of grid, and in deep shadow. Crops of the
  biggest drops show grid too faint for the mask that the first version had
  and the new one doesn't, and shadow noise with the same texture as pixel
  mode. Edges, faces and texture look unchanged.
- **Weak channels**: photosites past 4× their white-balance gain occur only
  near lights at night, about 0.07% of R0000508's sites. Their gains reached
  17× their white-balance gain before (81× with colour-aware gains alone),
  turning noise into black and white dots, some clipped at code 0.

### Pixel with edge-aware colour (experimental)

Added Dec 9, 2026, from the moiré experiment
(`experiments/moire/REPORT.md`, method B). Pixel with local gains assumes
colour changes slowly: its gains come from neighbours over a few
photosites, so where colour changes within that reach (the glow around a
light, fine coloured detail) they are wrong and a faint grid remains. This
mode estimates the colour at every photosite with a field that stays sharp
at hue edges, and it is Bayer only.

1. White-balance every photosite: `u = g_c·v`, so greys read the same on
   every colour.
2. Demodulate. Every photosite obeys `u = L + C1·s1 + C2·s2`, luminance plus
   two colour carriers that flip sign with the Bayer grid. Multiplying by a
   carrier and low-passing brings each colour signal to baseband. As
   *ratios* to luminance, `c = LP(u·s) / LP(u)`, they stay constant under
   constant hue however the brightness varies.
3. Diffuse the ratios (Perona–Malik, 5 steps): freely where hue is
   constant, hardly at all across a hue edge. The conductance comes from
   the hue gradient of a first, wider estimate, scaled by its median over
   the frame.
4. Each photosite's luminance is its own value divided by its colour
   factor, `L = u / (1 + c1·s1 + c2·s2)`, then weighted to grey as merge 4
   weighs colours.
5. **The exception.** Where that colour factor is small (a blue photosite
   under a red light), dividing by it would amplify noise or a wrong
   estimate, so the site's luminance fades to an additive estimate built
   from the neighbourhood, `u − C1·s1 − C2·s2`. This is the one place any
   mode lets neighbours set a value.
6. Blocks with a clipped photosite take merge 4's value, as in pixel with
   local gains.

Why the exception is needed: a version that kept the rule, fading those
sites to a neutral gain instead, lost 10 dB on coloured detail in the
experiment (colour zone plate 16.9 dB against 26.7). Any gain-only fallback
has to assume a colour, and grey is badly wrong there. The sites are few,
but they are where the colour estimate fails.

**Measured against the first pixel with local gains**, before its gains
became colour-aware (same day, merged afterwards); it has not been compared
with the colour-aware version yet, which already follows a clean colour step
as closely. In the experiment's synthetic benchmark this mode gains 1.7 dB
over that first version, with 12 times less invented detail, and wins clearly at
colour edges and on coloured text. It loses to pixel with local gains on
fine detail of constant colour (zone plate, neutral detail), where the wide
window is right, and plain bilinear demosaicing is close behind it overall.
On real crops it is as sharp as pixel with local gains, without the dot
pattern around bright lights or black dots in dark colours. It matches the
Python prototype to 6e-7 (`experiments/moire/tests/test_rust_edge_parity.py`).

Cost: about 4.7 s and 1.9 GB of memory per 26MP file on the release build,
against 2.1 s and 1.2 GB for colour-aware pixel with local gains. It stays
experimental until it has been judged by eye against colour-aware pixel with
local gains on many more real files.

### Round-2 experimental modes (Dec 10, 2026)

Three experimental Bayer-only modes ported from the three T2 contenders of
`experiments/moire/REPORT.md` ("Nine new paradigms, round 2"). All three
share `pixel-edge`'s front end (`crates/grmono/src/edge.rs`) and match their
Python prototypes to within 2e-3 on real GR IV crops
(`experiments/moire/tests/test_rust_v2_parity.py`).

- **`--mode pixel-mdl`** (`crates/grmono/src/mdl.rs`): alternates fitting a
  constrained mirror-symmetric 3-tap 2D linear predictor per 32×32 tile
  with ratio-domain Huber TV gradient steps on `(C1, C2)`. First method in
  the benchmark to break 23 dB on `weave` and cuts real streetlamp/plate
  carrier energy by 40–50%. About 7.5 s on a 26MP file (`R0000508.DNG`,
  30 MB compressed vs 31 MB for `pixel-edge`).
- **`--mode pixel-photon`** (`crates/grmono/src/photon.rs`): estimates the
  frame's Poisson–Gaussian noise model `(a, b)` from same-colour second
  differences, converts to real electron counts, and completes absorbed dye
  photons via the exact Gamma–Poisson posterior with signal-preserving
  structural variance (`sig_boost = 8.0`, `cv_min = 0.02`). Identical to
  `pixel-edge` on clean frames; beat `pixel-edge` on 17 of 19 benchmark
  scenes and cut real shadow noise by 35–48%. About 5.3 s on a 26MP file
  (`R0000508.DNG`, 29 MB compressed).
- **`--mode pixel-hdr`** (`crates/grmono/src/hdr.rs`): identical to
  `pixel-edge` on unclipped blocks; where a clipped 2×2 block retains at
  least one unclipped colour channel (58–100% of clipped blocks on real GR
  IV shots), diffuses chromaticity ratios inward from bright interior
  unclipped halos and reconstructs the highlight smoothly from unclipped
  companion sites instead of falling back to a 2×2 `merge4` staircase.
  About 7.3 s on a 26MP file (`R0000508.DNG`, 31 MB compressed).

### Write the DNG

- Values: 16-bit with a small fixed offset, and BlackLevel set to that
  offset, so below-black noise survives. WhiteLevel = 65535.
- BaselineExposure: carry over the input's value; add to it, never overwrite
  it, if brightness needs adjusting.
- Metadata by allowlist: EXIF exposure, lens and date; Make/Model;
  Orientation. UniqueCameraModel gets a distinct value
  ("RICOH GR IV mono preview") so Lightroom doesn't apply the colour GR IV's
  profile. Never carry over CFAPattern, CFARepeatPatternDim,
  BlackLevelRepeatDim, AsShotNeutral, AnalogBalance, ColorMatrix*,
  ForwardMatrix*, CameraCalibration* or CalibrationIlluminant*.
- Opcodes: parse, never copy raw bytes.
  - In OpcodeList3, keep FixVignetteRadial. Rewrite a 3-plane
    WarpRectilinear to 1 plane, keeping the green plane's coefficients.
  - Skip GainMap and any unknown opcode with a warning. Skip OpcodeList1/2
    with a warning.
  - In merge 4, halve any field given in pixels; WarpRectilinear and
    FixVignetteRadial use normalised coordinates and stay as they are.
  - Step 0 shows which opcodes GR IV files actually carry, which sets how
    much of this gets built.
- Compression: none in v1 (about 52MB per file in pixel mode, 13MB in
  merge 4). Lossless JPEG later.
- Preview: none in v1. Add a small 8-bit greyscale preview if Finder, Quick
  Look or Photos show blanks.
- Name: `<input stem>_mono-<mode>[-<filter>].dng`, written next to the input
  unless `--out-dir` is given.

## Command line

One binary, `grmono`. It takes files and folders, converts every `.dng` it
finds at the top level of each folder (not subfolders), and keeps going past
a bad file. Files that are already mono DNGs (SamplesPerPixel = 1), such as
its own earlier outputs, are skipped and counted as skipped, not failed. It
exits non-zero if any file failed.

    grmono [OPTIONS] <INPUT>...

      --mode <merge4|pixel|pixel-local|pixel-edge|pixel-mdl|pixel-photon|pixel-hdr>
                                conversion mode            [default: merge4]
      --filter <none|red>       filter emulation preset    [default: none]
      --weights <R,G,B>         custom channel weights (overrides --filter)
      --out-dir <DIR>           where to write             [default: next to input]
      --overwrite               replace existing outputs   [default: skip them]
      --uncompressed            store pixels uncompressed  [default: lossless JPEG]
  --precision <full|sensor> how finely values are stored [default: full]

Example: `grmono --mode pixel ~/Pictures/GR/2026-12-05/` writes
`R0001234_mono-pixel.dng` beside each original.

## Risks, order of work, open questions

The biggest risk is whether the user's raw editor accepts a home-made mono
DNG. Prove that first, before any conversion maths.

Risks

- **Editor acceptance**: editors may reject or mis-render a single-channel
  LinearRaw DNG from an unknown camera model. Apple lists monochrome raw
  support model by model (e.g. specific Leica Monochroms), so a generic mono
  DNG in Photos is uncertain. In 2015, Monochrom DNGs crashed Photos
  libraries, so test Photos only in a throwaway library. Mitigation: step 1
  and the verification checks below.
- **dng crate capabilities**: confirm it can write to memory, write LinearRaw
  with SamplesPerPixel = 1, and write custom opcode lists. If it can't, write
  the TIFF structure directly.
- **rawler**: may not expose every tag needed (per-position black levels,
  AsShotNeutral, opcode lists, Orientation), and may not build for
  WebAssembly. Missing tags are read with the dng crate; the WebAssembly side
  is handled by the feature gate.
- **CFA phase**: an odd ActiveArea offset silently swaps red and blue if the
  pattern isn't shifted (see Design).
- **Opcodes**: unknown which ones GR IV files carry. Copying them verbatim
  into a 1-plane file breaks the spec, hence parsing. A skipped GainMap
  leaves corners darker than the camera's own rendering.
- **White balance in pixel mode**: tones depend on the in-camera WB setting;
  a badly wrong preset shows a grid on neutrals.

Order of work

0. Inspect real files. Dump every tag of 2–3 GR IV DNGs, including a
   high-ISO shot and a portrait-orientation shot. Record: compression, bit
   depth, LinearizationTable, ActiveArea and whether its offset is odd, black
   levels per position, BaselineExposure, Orientation, and the opcodes in
   lists 1, 2 and 3. This decides the decoder and how much opcode work is
   needed.
1. Prove the output format. Write a synthetic flat-grey mono DNG to memory
   with the dng crate. Run Adobe's `dng_validate` on it, then open it in
   Lightroom, then in Apple Photos using a throwaway library.
2. Decode a real GR IV DNG with the chosen decoder into the CFA buffer type.
3. Merge 4, with its unit tests.
4. Pixel by pixel, with its unit tests.
5. Red filter preset and custom weights.
6. Opcode parsing and rewriting, scoped by step 0.
7. CLI: folder scan, skip rules, naming, error reporting.

Calls made in this design (check these)

- Merge 4 is the default mode.
- Red preset weights start at R 1.0, G 0.1, B 0.02, tuned by eye later.
- In both modes, white is where a neutral grey's first channel clips, and
  output is clamped there.
- Black offset of 1024 in the 16-bit output; the exact value is the builder's
  choice.
- Folder scans are top level only; mono DNG inputs are skipped.
- v1 output is uncompressed and has no embedded preview.
- Tool name `grmono`.

## Verification

- Unit tests on synthetic mosaics: flat grey gives flat output in both modes;
  an odd ActiveArea offset keeps colours in place; below-black noise
  survives; blown neutral highlights come out uniform white in pixel mode; a
  neutral at first clip maps to exactly white in merge 4.
- Every kind of output file passes Adobe's `dng_validate` from the DNG SDK.
- CI: the WebAssembly cargo check above.
- By eye: a shot with a blown sky, opened in Lightroom with Highlights at
  −100, shows no checkerboard in pixel mode.

## Implementation notes

Where the build departs from the design above, or settles a question the
design left open (Dec 8, 2026).

**The `dng` crate is not used.** It is licensed AGPL-3.0, which the design
didn't weigh. It would make the whole tool AGPL, and the planned web build
would come under the AGPL's network clause. The design's own fallback ("write
the TIFF structure directly") is used instead: `grmono::tiff` is a small
reader and writer of classic TIFF. It writes to a `Vec<u8>` and gives full
control over LinearRaw, SamplesPerPixel = 1 and opcode lists.

**Decoder.** Tags are always read by the crate's own parser, so rawler's
gaps in tag coverage don't matter. Pixel data is decoded natively when it is
uncompressed (strips or tiles, 1–16 bits). Anything compressed goes to
rawler, behind the default-on `rawler` feature. So the whole library already
builds for WebAssembly and converts uncompressed DNGs there. Step 0 found
that GR IV DNGs are **lossless-JPEG compressed** (Compression 7), so real
files always need rawler. A WebAssembly build without it cannot convert
them; the web build needs rawler compiled to WebAssembly, or a native
lossless-JPEG decoder.

**CFA phase, answered.** rawler *does* shift CFAPattern, into full-image
coordinates. grmono doesn't use rawler's pattern. It crops to the ActiveArea
first and reads both CFAPattern and BlackLevel's repeat pattern from that
corner. That is how Adobe's DNG SDK reads them, so no shift is needed for any
offset. Tests cover odd offsets in either or both axes, and all four Bayer
phases.

**rawler dithers LinearizationTable lookups** (rawspeed style: random noise
of up to ±¼ table step). That would bake in noise and make output differ run
to run. grmono passes rawler a copy with the table's count zeroed and
applies the exact lookup itself.

**BlackLevelDeltaH/V**, which the design didn't mention, are folded into the
per-position black levels as averages by row and column parity. A warning
is raised if they vary by more than half a DN.

**AsShotNeutral missing**: assumed (1, 1, 1), with a warning.

**DefaultCrop in merge 4**: halved, keeping only whole output pixels inside
the original crop (origin rounded up, far edge rounded down).

**DNG versions**: DNGVersion 1.4. DNGBackwardVersion is 1.3 when an opcode
list is written (opcode lists need it) and 1.1 otherwise.

**Custom weights in file names**: `--weights 1,0.3,0.05` gives
`…_mono-merge4-w1_0.3_0.05.dng`, so different weightings don't overwrite
each other.

**CLI extras**: outputs are written to an O_EXCL temporary file and renamed
into place. Two inputs mapping to one output name in a single run are
reported as a failure instead of overwriting each other. Decoder panics are
caught per file.

**Compressed output** (`Compression::LosslessJpeg`): pixel
data is stored as 256×256 tiles, each a one-component, 16-bit lossless JPEG
(Compression 7), encoded with rawler's `ljpeg92` encoder. Each tile is
encoded with all seven predictors of ITU T.81 table H.1 and keeps the
smallest; the predictor sits in each tile's own scan header, so readers
need nothing extra. Until Dec 10, 2026 every tile used predictor 1. Edge
tiles repeat the last row and column. Everything else in the file is
the same as uncompressed output. The CLI writes it by default since Dec 9,
2026 (`--uncompressed` opts out; `--compress` is still accepted, hidden).
The library's default stays `Compression::None`, because lossless JPEG
needs the `rawler` feature: without it, it is refused as an invalid
option. The residuals are dominated by noise, so lossless compression of
16-bit codes saves only about a third.

**Stored precision** (`Precision`): `Full`, the default, maps 0.0 to 1024
and 1.0 to 65535 whatever the input, about four codes per level of a
14-bit camera. `Sensor` (`--precision sensor`, added Dec 10, 2026) gives
one code per input level, counted from the lowest black level to white,
multiplied by the ratio of the largest to the smallest non-zero filter
weight and capped at `Full`'s range. The headroom under black shrinks in
proportion (258 codes on the GR IV). White balance gains and merge 4's
shares only coarsen input steps or average noise down by less than they
shrink levels, so they need no allowance; a weight far below the others
does, because it scales its channel's levels and noise down by that much.
That is why `--filter red` (weights 1, 0.1, 0.02) keeps `Full`.

**Hostile input**: the TIFF reader caps IFD count, nesting, entry count and
total copied tag bytes. Images over 400M photosites are refused before
allocation. Non-finite crops are ignored.

### Verified on real files (Dec 8, 2026)

11 GR IV DNGs, including 3 portrait shots and 2 night shots:

- **Step 0.** All are 6304×4224, 14-bit, lossless-JPEG compressed, with
  CFAPattern RGGB (0, 1, 1, 2), ActiveArea 34, 26, 4194, 6250 (even
  offset), DefaultCrop 28, 24 + 6192×4128, a 2×2 BlackLevel and no opcode
  lists. BlackLevel is 64 (WhiteLevel about 16317) on most files, but 1024
  (WhiteLevel about 15353) on the two night shots, R0000508 and R0000509.
  BlackLevelDeltaH/V and LinearizationTable are absent.
- **The rawler path on real compressed data.** All 11 converted in merge 4
  with no warnings, in 2.7 s in all. Three were also converted in pixel mode.
- **Skip rules.** A second run skipped all 11, and a run over the output
  folder skipped every file as already monochrome.
- **Apple ImageIO** opens every merge 4 and pixel output. The rendered
  tones look right, and portrait shots (Orientation 6) display upright.
- **Pixel mode against merge 4.** At 100% on a red traffic light, pixel mode
  shows the expected filter grid and merge 4 does not.

### Compressed output, verified on real files (Dec 9, 2026)

The same 11 files, in merge 4, pixel and pixel-local:

- **Size.** Lossless JPEG outputs average 68% of the uncompressed size in
  merge 4 (8.8MB against 12.9MB), 71% in pixel (37.3MB against 51.8MB) and
  65% in pixel-local (33.7MB). Encoding adds well under a second per batch.
- **Exact.** Apple ImageIO renders all 11 merge 4 outputs and 6 pixel and
  pixel-local outputs bit-identically to their uncompressed twins. Unit
  tests decode every tile with rawler's decoder and compare each code,
  including 0, 65535 and jumps of 32768 that wrap in 16-bit prediction.
- **Uncompressed output is unchanged.** All 33 uncompressed outputs are
  byte-identical to those of the build before this change.

### Per-tile predictor, verified on real files (Dec 10, 2026)

No single predictor won everywhere. Predictor 4 (a + b − c) was best on
the GR IV but up to 3% worse than predictor 1 in pixel-local on the Leica
M240 and X100S. Choosing per tile beat every fixed predictor in every case:

| Camera, mode (files) | Predictor 1, total | Per tile, total | Change |
|---|---|---|---|
| GR IV merge 4 (8) | 74.2MB | 66.0MB | −11.1% |
| GR IV pixel (8) | 318MB | 293MB | −7.9% |
| GR IV pixel-local (8) | 284MB | 267MB | −6.2% |
| GR IV pixel-edge (8) | 269MB | 248MB | −7.8% |
| M240 merge 4 (3) | 24.1MB | 23.2MB | −3.8% |
| M240 pixel-local (3) | 101MB | 97.3MB | −3.4% |
| M240 pixel-edge (3) | 93.8MB | 89.0MB | −5.1% |
| X100S pixel-local (3) | 65.4MB | 64.0MB | −2.2% |

- **Time.** About 0.1–0.2 s more per file in pixel mode, where encoding
  is the largest share; the slower modes barely notice.
- **Exact.** Apple ImageIO renders 14 outputs (GR IV and M240 in merge 4
  and pixel-local, X100S in pixel-local) bit-identically to their
  uncompressed twins. Their tiles use predictors 1, 2, 4, 5, 6 and 7
  (predictor 7 most often; 3 never won). A unit test round-trips a tile of
  full-range noise and ±32768 jumps through rawler's decoder with each of
  the seven predictors.

### Sensor precision, verified on real files (Dec 10, 2026)

Read noise had to be measured in the image: the GR IV's border outside
ActiveArea is not masked (its mean is about 100 against a black of 64).
In each file's darkest 1% of photosites, same-colour second differences
give a noise floor of 1.8–3 input levels at the very least, and usually
3–10. A step of one level adds uniform rounding noise of 0.29 levels RMS.

Each row compares `--precision full` with `sensor`, both lossless JPEG.
Added noise is the worst file's increase in noise in its darkest 1%,
taken per CFA position from the `full` output; correlated neighbours make
that noise read low, so the figure errs high.

| Camera, mode (files) | Full | Sensor | Change | Worst added noise |
|---|---|---|---|---|
| GR IV merge 4 (10) | 79.8MB | 63.3MB | −20.6% | 1.1% |
| GR IV pixel (10) | 351MB | 285MB | −18.7% | 0.3% |
| GR IV pixel-local (10) | 322MB | 256MB | −20.4% | 0.3% |
| GR IV pixel-edge (10) | 298MB | 233MB | −22.0% | 1.9% |
| GR IV merge 4 and pixel-local, red filter (10) | | | 0% | 0% (keeps `Full`) |
| M240 merge 4 (3) | 23.2MB | 18.5MB | −20.5% | 0.1% |
| M240 pixel-local (3) | 97.3MB | 78.3MB | −19.5% | 0.04% |
| M240 pixel-edge (3) | 89.0MB | 69.9MB | −21.4% | 0.1% |
| X100S pixel-local (3) | 64.0MB | 51.6MB | −19.4% | 0.01% |

- **Rendering.** Apple ImageIO renders 9 `sensor` outputs (GR IV merge 4,
  pixel-local and pixel-edge, including both night shots; M240 and X100S
  pixel-local) with the same mean as `full` to within 1 in 65535; pixels
  differ by 2–5 in 65535 on average and 79 at most.
- **`Full` is unchanged.** Merge 4 and pixel-local outputs of GR IV and
  X100S files are byte-identical to those of the build before this change.
- **Not measured:** `--mode pixel --filter red`, where green sites are
  scaled to 0.1 and need the spread allowance most. The cap keeps it at
  `Full`, so it is unchanged by construction.

### Wider camera support (Dec 9, 2026)

Planned in
[docs/superpowers/plans/2026-12-09-wider-camera-support.md](superpowers/plans/2026-12-09-wider-camera-support.md),
which records the sample survey and the calls below.

- **Any 2×2 Bayer DNG.** `CfaImage` holds an N×M pattern with one black
  level per pattern position, both still anchored at the ActiveArea corner.
  BlackLevelRepeatDim must divide the pattern. Bayer output is
  byte-identical to the build before (checked on synthetic files and on
  342 real outputs in every mode and filter).
- **X-Trans** (6×6). Pixel mode works per pattern position. Merge 4 is
  refused with an error naming pixel-local, never swapped for another mode
  silently, because the output name says `merge4`. Pixel-local runs on a
  grid of 3×3 cells with one gain per colour. Cells start at the first
  offset where every cell holds 2 red, 5 green and 2 blue photosites: one
  column in on the X100S. Sites outside whole cells use the nearest cell's
  gains. The gains' reach is set in photosites (4, and 3 for the colour
  guide), which is exactly the old 2 and 1.5 blocks on Bayer.
- **OpcodeList2 FixVignetteRadial** moves to the front of OpcodeList3. It
  is a gain in normalised coordinates, so it applies the same way to the
  linear mono image, and placing it first keeps it ahead of any warp. Every
  other list-2 opcode is skipped with a warning; list 1 is still dropped.
- **Raw files that aren't DNG** in a scanned folder get one note per
  folder pointing to Adobe DNG Converter. Naming one directly fails with
  the same advice.
- The red filter and presets are not retuned per camera.

### Verified on real files, other cameras (Dec 9, 2026)

- **Leica M (Typ 240)**: 24 in-camera DNGs (BGGR, lossless JPEG, no
  ActiveArea, BlackLevel 0). **Canon EOS 5D Mark III**: 3 DNGs from Adobe DNG
  Converter. Both convert in every mode and filter with no warnings, and
  were byte-identical before and after the change.
- **Fujifilm X100S**: 9 DNGs from Adobe DNG Converter (6×6 X-Trans,
  FixVignetteRadial in list 2, WarpRectilinear in list 3). All 9 convert in
  pixel and pixel-local, with and without the red filter, with no
  warnings, in 0.7 s (pixel) and 2.9 s (pixel-local) for the batch. Merge 4
  refuses them.
- **No grid in pixel-local.** On a 180×300 patch of blue sky at 100%, the
  spread of the 36 X-Trans phase means falls from 18.9 (pixel) to 0.26
  (pixel-local) 8-bit levels.
- **Vignetting carried over.** Apple ImageIO applies the promoted opcode:
  the sky's top-left corner against its top centre goes from 0.73 to 0.92.
- **Canon CR2s** in the same folder get the note and are left alone.

### Not yet verified

These need tools or files that weren't available while building:

- `dng_validate` on each kind of output: merge 4, pixel, lossless JPEG,
  and with an OpcodeList3. No sample so far carries an opcode list.
- Lightroom, and Photos in a throwaway library. Apple's ImageIO (the engine
  behind Photos and Quick Look) opens both synthetic and real outputs and
  honours their crop.
- That rawler's decode of real files is exact. There is no second decoder
  to compare it with on compressed data.
- The by-eye blown-sky check in pixel mode. No sample has a blown sky.
