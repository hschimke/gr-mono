# grmono

Turn colour Ricoh GR IV DNGs into linear **monochrome DNGs** without
demosaicing, to preview how a GR IV Monochrome would render your own shots.
The output is a raw file you edit in Lightroom like a real Monochrome file.
Colour DNGs from other cameras become mono raw files the same way: see
[Cameras](#cameras).

The design is in [docs/design.md](docs/design.md), and its
[implementation notes](docs/design.md#implementation-notes) list where the
build departs from it.

## Use

```bash
cargo install --path crates/grmono-cli
```

```bash
grmono ~/Pictures/GR/2026-12-05/
```

```
grmono [OPTIONS] <INPUT>...

  --preset <best|day|night> settings that suit most shots of that kind
  --mode <merge4|pixel|pixel-local|pixel-edge|pixel-mdl|pixel-photon|pixel-hdr>
                            conversion mode            [default: merge4]
  --filter <none|red>       colour filter to emulate   [default: none]
  --weights <R,G,B>         custom channel weights (overrides --filter)
  --out-dir <DIR>           where to write             [default: next to input]
  --overwrite               replace existing outputs   [default: skip them]
  --uncompressed            store pixels uncompressed  [default: lossless JPEG]
  --precision <full|sensor> how finely values are stored [default: full]
```

- **merge4**: one pixel per 2×2 block. About 6.5MP, clean tones, no grid.
- **pixel**: one pixel per photosite. Full 26MP, with a filter grid on
  saturated colours.
- **pixel-local**: one pixel per photosite, each scaled by a gain taken
  from neighbouring photosites of similar colour. Full 26MP, no grid, and
  the same tones as merge 4. It looks at neighbouring photosites, which
  only set the gains: see the
  [design](docs/design.md#pixel-with-local-gains).
- **pixel-edge** (experimental): like pixel-local, but the colour follows
  hue edges, so colour boundaries and coloured detail leave no grid either.
  Where a photosite's own channel is too weak to trust, its value is built
  from its neighbours: the one mode that does that. Bayer only, about twice
  as slow as pixel-local, and needs about 2 GB of memory per file. See the
  [design](docs/design.md#pixel-with-edge-aware-colour-experimental).
- **pixel-mdl** (experimental): starts from pixel-edge and refines the
  colour carriers with a tile-wise 2D linear-predictive MDL objective plus
  ratio Huber TV, cutting residual grid on fine weaves and bright night
  lights. Bayer only, about 7.5 s per 26MP file.
- **pixel-photon** (experimental): starts from pixel-edge, estimates the
  frame's Poisson–Gaussian noise in electron counts, and completes absorbed
  dye photons via a Gamma–Poisson posterior. Leaves clean frames identical
  to pixel-edge while cutting shadow and weak-channel noise. Bayer only,
  about 5.3 s per 26MP file.
- **pixel-hdr** (experimental): identical to pixel-edge on unclipped
  blocks, while recovering partially clipped highlights from unclipped
  companion channels instead of falling back to a 2×2 merge 4 staircase.
  Bayer only, about 7.3 s per 26MP file.

If you don't want to pick, use a preset. They come from comparing every
mode on 30 GR IV samples:

| Preset | Same as | For |
|---|---|---|
| `best` | `--mode pixel-local` | Most shots. Full size, no grid, sharper than merge 4. |
| `day` | `--mode pixel-local --filter red` | Daylight, especially blue sky and clouds. Darkens blue and green, so skin and red objects come out lighter. |
| `night` | `--mode merge4` | High ISO and artificial light. Averaging four photosites halves the noise, and there is no grid in the glow around lights, where pixel-local still leaves a little. |

`--mode`, `--filter` and `--weights` override the preset's choices, so
`--preset day --filter none` is `best`. Outputs keep their usual names,
so a preset's output is the same file as the equivalent flags'.

Pixels are stored with lossless JPEG, as the camera does; `--uncompressed`
turns that off. Compressed files come out at about 68% of the size in
merge 4 and 65–71% in the full-size modes, with identical values. It needs
the `rawler` feature, which the CLI always has.

`--precision sensor` stores one step per camera level instead of about
four, and files come out about 20% smaller again. The dropped steps are far
below the sensor's own noise: in the deep shadows of every sample tested,
it adds at most 2% to the noise and changes no tone. Under a filter that
weights one channel far below the others (such as `--filter red`) it keeps
full precision, so files there are unchanged.

Outputs are named `<stem>_mono-<mode>[-<filter>].dng`. Originals are never
modified. Folders are scanned at the top level only. Already-mono DNGs,
including earlier outputs, are skipped. The exit status is non-zero if any
file failed.

## Cameras

| Camera | Files | Modes |
|---|---|---|
| Ricoh GR IV | in-camera DNG | all |
| Leica M (Typ 240) | in-camera DNG | all |
| Canon EOS 5D Mark III | DNG from Adobe DNG Converter | all |
| Fujifilm X100S (X-Trans) | DNG from Adobe DNG Converter | `pixel` and `pixel-local` only |

These are the cameras checked on real files. Any other colour DNG with a
2×2 Bayer filter should work in every mode.

- **X-Trans.** Merge 4 needs a 2×2 Bayer filter, so it refuses X-Trans
  files with an error. That includes the default mode and `--preset night`.
  Use `--preset best` or `--mode pixel-local`. Pixel-local works on 3×3
  cells for X-Trans and leaves no grid.
- **Other raw formats** (CR2, NEF, RAF, ARW and so on) aren't read. Convert
  them to DNG first, for example with Adobe DNG Converter. A folder scan
  prints one note for each folder that has such files.
- **The red filter and the presets** were tuned on the GR IV. Other
  cameras' colour filters differ, so the same settings can give somewhat
  different tones.

## Layout

| Crate | What |
|---|---|
| [`grmono`](crates/grmono) | Library, bytes in and bytes out: `convert(&[u8], &Options) -> Result<Converted, Error>`. No file system access and no printing. |
| [`grmono-cli`](crates/grmono-cli) | The `grmono` binary: arguments, folders, naming, overwrite rules, reporting. |

Library features:

- `rawler` (default): decodes compressed DNGs through rawler, pinned at
  `=0.8.0`, and provides the encoder for `Compression::LosslessJpeg`.
  Uncompressed DNGs are decoded natively and uncompressed output is written
  natively, so the library builds and works without it, WebAssembly
  included.
- `parallel`: runs the per-pixel maths on rayon. The CLI turns it on.
- `synth`: synthetic DNG builder for tests.

## Develop

```bash
cargo test --workspace
```

```bash
cargo check -p grmono --target wasm32-unknown-unknown --no-default-features
```

Inspect real files (design step 0):

```bash
cargo run -p grmono --example inspect -- R0001234.DNG
```

Write synthetic test DNGs to check in `dng_validate`, Lightroom or Photos
(design step 1). Add `full` for a 26MP frame:

```bash
cargo run -p grmono --example synthetic --features synth -- /tmp/grmono-synth
```

## Licence

The licence is not chosen yet. The decoder dependency, rawler, is LGPL-2.1.
The `dng` crate the design named is AGPL-3.0, so it is not used (see the
design's implementation notes).
