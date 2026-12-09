# Moiré and PDE full-size mono: results

Dec 9, 2026 · branch `claude/moire-pattern-analysis-6f2d7c` ·
[design](../../docs/superpowers/specs/2026-12-09-moire-pde-mono-design.md) ·
[plan](../../docs/superpowers/plans/2026-12-09-moire-pde-mono.md)

## Verdict

- **Pixel-local's weak spot is real and large.** Where hue changes within a
  few photosites (coloured text, colour edges, lights) it invents more false
  detail than any other full-size method except plain pixel mode. Its mean
  false-detail score is 20, against 0.4–5 for everything built here. Where
  hue is constant (the colour zone plate, neutral detail) it is still the
  best.
- **B, edge-aware diffusion of colour ratios, is the best balance.** It gains
  1.7 dB over pixel-local with 12× less false detail. On real crops it looks
  as sharp as pixel-local, without the dot pattern by lights and without the
  black dots on weak channels.
- **But plain bilinear demosaicing is close behind B.** It scores 32.1 dB
  against B's 32.7, invents the least detail of anything (0.39 against B's
  1.68), and wins on colour edges, coloured text and heavy noise. B earns
  its place only through detail where hue is smooth: zone plate 26.2 dB
  against 22.7, neutral detail 24.4 against 19.1, texture 35.0 against
  33.5. Any port of B must beat bilinear on real files, not just
  pixel-local.
- **C, variational reconstruction, has the highest mean PSNR (33.4 dB), but
  it isn't trustworthy yet.** Tuned honestly for PSNR it invents more detail
  at colour edges than B does (false detail 23 against 6). An earlier tuning
  showed how sensitive it is: λ = μ = 1e-3, fitted on one seed at the wrong
  crop size, gave 33.7 dB with false detail 1.1. It is also about 200× slower
  than B in Python.
- **D, the de-hummer, is the safest and least sharp.** After a tuning bug was
  fixed (below), its fallback to merge 4 *helps*: switching the fallback off
  cost it 2–11 dB on the scenes checked. Its softness comes from the tracker itself. In 1D,
  brightness detail at Nyquist and colour can't be told apart, so tracking
  each line alone gives up detail. Among the full-size methods it has the
  second-lowest false detail (0.70, after bilinear) and the best red-light score (52.7 dB).
- **No fixed colour window wins everywhere, and switching between two didn't
  fix that.** The hybrid (H), pixel-local's wide window where hue is smooth
  and B's narrow one at hue edges, collapsed into B once tuned. Its switch
  can't tell fine detail from a hue edge well enough: a wrong choice at an
  edge costs more than the wide window gains on detail. See
  [The hybrid](#the-hybrid-h).

## What was built

Everything is in `experiments/moire/` and runs with `uv`. It is Python
prototype code, not part of `grmono`.

| Name | Idea | Source |
|---|---|---|
| `merge4_up`, `pixel`, `pixel_local` | The existing modes. `pixel_local` is a port that matches the Rust output to 1e-4. | `moire/baselines.py` |
| `bilinear` | Textbook bilinear demosaic, then the mono weights. A reference point. | `moire/baselines.py` |
| `A_carrier` | Additive Dubois-style demodulation of the three Bayer carriers. The two copies of C2 are blended per site by local calm. | `moire/carrier.py` |
| `A_ratio` | The same, but it demodulates colour **ratios**, `LP(u·s)/LP(u)`, then `L = u/(1+c·s)`. | `moire/carrier.py` |
| `B_diffusion` (`_D`) | A 3×3 binomial kills the exact carriers. Perona–Malik diffusion of the ratio products follows, gated by hue gradients. Seeded from A (or D). | `moire/diffusion.py` |
| `C_variational` | Fits `u = L·(1 + c1·s1 + c2·s2)` with total variation on hue and a light total variation on L. Solved by monotone gradient descent, from B. | `moire/variational.py` |
| `H_hybrid`, `H_edge_only` | Blends pixel-local's output (wide window) with B's (narrow window), by a switch that turns on at hue edges. `H_edge_only` uses the gradient of the wide hue field alone; `H_hybrid` also switches where B and the wide field disagree. | `moire/hybrid.py` |
| `D_dehum` | Each row and column is an audio track, with the grid as hum at Nyquist. A log-domain Kalman/RTS smoother tracks it with jump re-lock, and row/column disagreement triggers a merge 4 fallback. | `moire/dehum.py` |

All of them share one identity, `v = L + C1·s1 + C2·s2` (`moire/cfa.py`), so
any carrier estimate turns into mono the same way. Five safety tests run
against every method: clipped highlights, shadow noise, Bayer phase, the red
filter, and frame borders. All pass except that `pixel` is marked as an
expected failure on three of them, as designed. 106 tests in all.

## Synthetic benchmark

Six 512² scenes: colour zone plate, text on colour, colour edges, small red
lights with glow, texture, and neutral detail. All but texture are rendered
at 4× and box-filtered to model the photosite aperture. Texture is generated
directly at 512² as band-limited noise.

Each is scored at three noise levels (none, ISO-like gain 4000 and 400) on
seeds 2–4. B, C, D and H were tuned on seeds 0–1 only, on 256² centre crops,
with the same iteration counts as the benchmark
([`results/tuning.csv`](results/tuning.csv)). Full rows are in
[`results/bench.csv`](results/bench.csv).

Mean over every case (PSNR in dB; false detail is the fine-scale energy the
output has beyond the truth's, lower is better):

| Method | PSNR | Mid band kept | False detail | Time per 512² (8 jobs in parallel) |
|---|---|---|---|---|
| merge4_up | 29.7 | 0.38 | 0.65 | 0.001 s |
| pixel_local | 31.0 | −1.19 | 20.4 | 0.02 s |
| bilinear | 32.1 | **0.64** | **0.39** | 0.02 s |
| A_carrier | 31.7 | 0.37 | 3.85 | 0.06 s |
| A_ratio | 32.6 | 0.23 | 4.94 | 0.10 s |
| D_dehum | 31.4 | 0.58 | 0.70 | 0.5 s |
| B_diffusion | 32.7 | 0.54 | 1.68 | 0.24 s |
| B_diffusion_D | 32.8 | 0.53 | 1.82 | 0.65 s |
| C_variational | **33.4** | 0.20 | 4.51 | 53 s |
| H_hybrid | 32.7 | 0.54 | 1.68 | 0.31 s |
| H_edge_only | 32.6 | 0.24 | 3.89 | 0.31 s |

(`pixel` averages 37.5 only because it is exact on the neutral scene, 130 dB.
Everywhere else it is the worst.)

PSNR by scene:

| Method | Zone plate | Text on colour | Colour edges | Red light | Texture | Neutral detail |
|---|---|---|---|---|---|---|
| merge4_up | 20.2 | 22.5 | **40.9** | 47.3 | 31.0 | 16.5 |
| pixel_local | **31.2** | 14.1 | 25.4 | 47.5 | 36.9 | **31.1** |
| bilinear | 22.7 | **25.2** | 40.7 | 51.2 | 33.5 | 19.1 |
| A_ratio | 27.7 | 19.6 | 31.8 | 49.2 | **37.7** | 29.7 |
| D_dehum | 21.0 | 24.4 | 39.1 | **52.7** | 34.5 | 16.8 |
| B_diffusion | 26.2 | 23.7 | 36.9 | 50.1 | 35.0 | 24.4 |
| C_variational | 27.2 | 23.4 | 34.5 | 48.6 | 36.7 | 29.9 |
| H_hybrid | 26.2 | 23.7 | 36.9 | 50.1 | 35.0 | 24.4 |
| H_edge_only | 26.7 | 23.7 | 34.0 | 49.9 | 35.0 | 26.2 |

False detail by scene, for the full-size candidates:

| Method | Zone plate | Text | Colour edges | Red light | Texture | Neutral |
|---|---|---|---|---|---|---|
| pixel_local | 0.16 | 5.69 | 106 | 10.2 | 0.30 | 0.012 |
| bilinear | 0.001 | 0.015 | 1.36 | 0.96 | 0.018 | 0.001 |
| A_ratio | 0.019 | 1.38 | 18.9 | 9.1 | 0.19 | 0.008 |
| D_dehum | 0.007 | 0.060 | 3.6 | 0.48 | 0.026 | 0.002 |
| B_diffusion | 0.028 | 0.32 | 6.0 | 3.6 | 0.084 | 0.005 |
| C_variational | 0.016 | 0.41 | 23.0 | 3.4 | 0.30 | 0.009 |
| H_hybrid | 0.028 | 0.32 | 6.1 | 3.6 | 0.084 | 0.005 |
| H_edge_only | 0.026 | 0.32 | 19.2 | 3.7 | 0.084 | 0.006 |

PSNR by noise level:

| Noise | Leader | Runner-up | pixel_local |
|---|---|---|---|
| None | C 37.2 | A_ratio 36.1 | 35.7 |
| Gain 4000 | C 34.3 | B_D 33.9 | 32.5 |
| Gain 400 (heavy) | bilinear 29.7 | B 29.5 | 24.9 |

Under heavy noise pixel-local multiplies noise on weak channels, and every
method built here beats it by 3.2–4.5 dB.

### What each rung added

1. **Ratios, not differences.** Colour *differences* grow with brightness, so
   additive demodulation (A_carrier, the textbook approach) mistakes
   brightness detail for colour. Ratios stay constant under constant hue.
   That's why pixel-local's multiplicative gains work at all, and why
   A_ratio gains 4.6 dB over A_carrier on the zone plate.
2. **A narrow, edge-aware window (B).** At colour edges B is 5.1 dB better
   than A_ratio and 11.5 dB better than pixel-local, with a third of
   A_ratio's false detail and a seventeenth of pixel-local's.
   - Tuning kept asking for *less* diffusion. The winner, 5 steps with κ at
     a quarter of the median hue gradient, sits on the edge of the grid, so
     B is not fully tuned.
   - B still trails merge 4 and bilinear on colour edges (36.9 against
     40.9 and 40.7).
3. **Total variation on hue (C).** It allows piecewise-constant hue with sharp
   boundaries, and it buys the best noise-free and gain-4000 scores. It does
   not reliably beat B at edges: tuned for mean PSNR, it trades edge accuracy
   (34.5 dB, false detail 23) for smooth-hue detail (neutral 29.9 against B's
   24.4). On a smooth ramp its false detail is about 3e-9, against
   pixel-local's 2e-3, measured in the tests.
4. **The wildcard (D).** In 1D, brightness detail at Nyquist and colour are
   genuinely indistinguishable, so each line alone can't keep that detail.
   The row/column disagreement fallback limits the damage. D's real strength
   is that dim, weak-channel sites are filled from neighbours rather than
   amplified, so it has no black dots, and it has very little false detail
   anywhere.

### The hybrid (H)

The hypothesis was that one method could keep pixel-local's 31 dB on the
zone plate and neutral detail, and B's behaviour at colour edges. It didn't.

- **The switch.** `H_edge_only` turns on where the *wide* hue field has a
  steep gradient, then widens and softens the result. The idea was that
  brightness detail near Nyquist barely survives the wide window, so it
  wouldn't trip the switch, while a real hue edge would.
- **On clean test patterns it works.** The switch averages 0.03 on a zone
  plate strip and reaches 0.98 at a colour step (`tests/test_hybrid.py`).
- **On the benchmark, tuning turned it nearly always on.** The best
  threshold (0.01) and widening (33 photosites) both sit on the edge of the
  grid; every step towards a less sensitive or narrower switch scored worse, on PSNR and on false detail. Tuned, the
  switch picks the narrow window on 88% of the zone plate, 58% of neutral
  detail and all of the texture. It then scores 32.6 dB, below B, with 2.3×
  B's false detail. Colour edges are worst (34.0 dB, false detail 19
  against B's 6): where it misses an edge, pixel-local's colour bleeds
  across it.
- **What it keeps.** Some of the wide window's gain survives on smooth-hue
  detail: zone plate 26.7 against B's 26.2, neutral detail 26.2 against
  24.4. The noise-free mean rises to 35.4 against B's 34.9.
- **The second trigger.** Fine coloured detail, like text, is averaged
  away by the wide field, so its gradient never fires there. `H_hybrid` adds
  a second trigger where B's and the wide field's hue disagree. That fires
  on coloured text, but just as readily on brightness detail aliased into
  colour, which looks the same locally. Tuning drove its threshold to the
  bottom of the grid too, so it picks the narrow window almost everywhere
  (98–100% on zone plate, text and texture). It is B to within 0.05 dB on
  every scene.
- **Why.** A wrong "wide" at an edge costs far more PSNR, and far more
  invented detail, than a wrong "narrow" on detail. Any local switch built
  from these two estimates will be tuned towards narrow. Separating fine
  constant-hue detail from fine hue change needs more information than
  either window has, which is what C's global fit tries to supply.
- **On real crops** both hybrids look like B, with no dot pattern by the
  lights and no black dots.

## Real GR IV crops

Nine crops, 384² photosites each, picked by eye; the automatic picker chose
sky and noise. Each contact sheet shows the central 192² at 3×, at the same
exposure for every method.

| Sample | Crops |
|---|---|
| R0000486 (daylight) | [windows](results/R0000486_windows_sheet.png), [foliage](results/R0000486_foliage_sheet.png), [antenna](results/R0000486_antenna_sheet.png) |
| R0000508 (night) | [tail lights](results/R0000508_taillights_sheet.png), [plate car](results/R0000508_plate_sheet.png), [street lamp](results/R0000508_streetlamp_sheet.png) |
| R0000523 | [shirt](results/R0000523_stripes_sheet.png), [leaves](results/R0000523_leaves_sheet.png), [face](results/R0000523_face_sheet.png) |

By eye:

- **pixel_local** is the sharpest and grainiest. It keeps a faint dot
  pattern in the glow around the tail lights, as the design already notes.
  It also shows isolated **black dots** in dark coloured areas (the shirt
  crop), which are weak channels amplified.
- **A_carrier and A_ratio** show the same black dots. A_carrier also leaves
  dark specks at the tip of a clipped light.
- **B** is as sharp as pixel-local on foliage, with no dot pattern and no
  black dots.
- **bilinear** is clean but visibly softer than B on foliage and the shirt.
- **C** with its final settings looks close to B, slightly smoother in noisy
  shadows. An earlier setting (λ = 1e-3) turned real grain into a painterly
  wash.
- **D** looks like merge 4 with less noise: soft, with no artefacts.
- **H_hybrid and H_edge_only** look like B.
- **Every neighbour-based method** shows a blocky staircase where a clipped
  light meets its glow. That is the shared clipped-block rule (all four
  sites take merge 4), not the methods. pixel-local has it too.

The grid metric is not useful on real crops (see
[`results/real.csv`](results/real.csv)). Every interpolating method,
bilinear included, scores 0.3–2.7%, against 0.05–0.9% for pixel-local,
because the metric can't separate real detail that lines up with the 2×2
blocks from an artefact grid. On synthetic scenes even the *truth* scores up
to 1.3%, which is why the benchmark uses the grid of the error instead.

## Caveats

- **The yardsticks are mine.** So are the scenes, the false-detail metric and
  the tuning objective (mean PSNR). Mean PSNR doesn't penalise invented
  detail, which is how C ended up tuned into it. A tuning objective with a
  false-detail penalty is the obvious fix.
- **Tuning and reporting scenes look alike.** Zone plate and neutral detail
  change only phase and hue offset with the seed. That isn't a leak, but the
  held-out seeds test less than they would for the other scenes.
- **Tuning stopped at grid edges.** B (5 steps, κ×0.25), D (Q_K 1e-2) and
  both hybrids sit on the edge of their grids. For the hybrids the edge is
  "always narrow", which is B itself.
- **A bug distorted D's first tuning.** D's fallback setting, and C's
  weights, were fixed as Python default arguments, so tuning them did
  nothing. This is fixed, re-tuned and covered by `tests/test_tunable.py`.
- **Timings are Python with 8 jobs sharing the CPU.** Single-threaded, C is
  about 20 s per 512², roughly half an hour for a full frame. B is a handful
  of separable filters and explicit diffusion steps, so a Rust port should
  land within a small multiple of pixel-local's 1.1 s per frame. That is an
  estimate, not measured.
- **Real-file quality is by eye only,** on nine crops, with no ground truth.

## Recommendation and next experiment

1. **Drop the window-switching hybrid.** Tested above, it tunes back into
   B. Pixel-local's lead on constant-hue detail can't be recovered by a
   local switch between the two windows.
2. **Tune against invented detail, not just PSNR,** for example by
   maximising PSNR subject to false detail no worse than bilinear's. Then
   re-run C: it is the method most likely to change rank.
3. **Keep D's noise model and log domain.** Feed its per-site trust into B's
   final step in place of the fixed `RATIO_TRUST` fade. That's the part of
   the wildcard that clearly worked: no black dots.
4. **Then port the winner to Rust as an experimental mode.** It must beat
   bilinear on real files by eye, not just pixel-local.

## Reproduce

From the repository root, once per sample:

```bash
cargo run --release -p grmono --example dump_cfa -- <path>/R0000508.DNG experiments/moire/data
```

Then from `experiments/moire`:

```bash
uv run pytest
PYTHONPATH=. uv run python tune.py D B C D2 B2 H H2 HE   # training seeds only
PYTHONPATH=. uv run python run_bench.py
PYTHONPATH=. uv run python run_real.py
```

`tune.py` appends to `results/tuning.csv`, and the best row ever written
wins, so delete the file first for a clean re-tune. `run_bench.py` and
`run_real.py` take method names to re-run only those, keeping the other
rows.
