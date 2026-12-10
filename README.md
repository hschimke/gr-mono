# grmono

Turn colour Ricoh GR IV DNGs into linear **monochrome DNGs** without
demosaicing, to preview how a GR IV Monochrome would render your own shots.
The output is a raw file you edit in Lightroom like a real Monochrome file.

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

  --mode <merge4|pixel|pixel-local|pixel-edge>
                            conversion mode            [default: merge4]
  --filter <none|red>       filter emulation preset    [default: none]
  --weights <R,G,B>         custom channel weights (overrides --filter)
  --out-dir <DIR>           where to write             [default: next to input]
  --overwrite               replace existing outputs   [default: skip them]
  --compress                lossless JPEG pixel data   [default: uncompressed]
```

- **merge4**: one pixel per 2×2 block. About 6.5MP, clean tones, no grid.
- **pixel**: one pixel per photosite. Full 26MP, with a filter grid on
  saturated colours.
- **pixel-local**: one pixel per photosite, each scaled by a gain that
  varies slowly across the frame. Full 26MP, no grid, and the same tones as
  merge 4. It looks at neighbouring photosites, which only set the gains: see the
  [design](docs/design.md#pixel-with-local-gains).
- **pixel-edge** (experimental): like pixel-local, but the colour follows
  hue edges, so colour boundaries and coloured detail leave no grid either.
  Where a photosite's own channel is too weak to trust, its value is built
  from its neighbours: the one mode that does that. About 4 times slower
  than pixel-local and needs about 2 GB of memory per file. See the
  [design](docs/design.md#pixel-with-edge-aware-colour-experimental).

`--compress` stores the pixels with lossless JPEG, as the camera does. Files
come out at about 68% of the size in merge 4 and 65–71% in the full-size
modes, with identical values. It needs the `rawler` feature, which the CLI
always has.

Outputs are named `<stem>_mono-<mode>[-<filter>].dng`. Originals are never
modified. Folders are scanned at the top level only. Already-mono DNGs,
including earlier outputs, are skipped. The exit status is non-zero if any
file failed.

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
