# Moiré and PDE full-size mono: results

Dec 9, 2026 · branch `claude/moire-pattern-analysis-6f2d7c` ·
[design](../../docs/superpowers/specs/2026-12-09-moire-pde-mono-design.md) ·
[plan](../../docs/superpowers/plans/2026-12-09-moire-pde-mono.md)

## Verdict

- **Most accurate: C, variational reconstruction.** On synthetic scenes with a
  known answer it beats pixel-local by **2.6 dB** on average and invents
  **18× less false detail**. But it is slow (about 20 s per 0.26MP in Python).
  On real high-ISO crops it smooths noise into a watercolour look, so its
  tuning doesn't carry over to real noise.
- **The one to port: B, edge-aware diffusion of colour ratios.** It gains
  **1.7 dB** over pixel-local with **12× less false detail**, at about
  0.3 s per 0.26MP in Python. On the real crops it looks the cleanest of the
  sharp methods.
- **Pixel-local still wins when hue is constant** (the colour zone plate,
  neutral detail). Where hue changes over a few photosites (coloured text,
  colour edges, lights) it is the worst full-size mode for invented detail.
- **D, the de-hummer, was the most interesting failure.** Its log-domain,
  noise-aware tracking removes the dark-dot artefacts the other ratio
  methods show, and it ties for best on the red light. But its moiré
  detector fires on real detail, so it falls back to merge 4 too often and
  comes out soft.
- **No fixed colour window wins everywhere.** That's the main lesson, and it
  points to the next experiment (see the end).

## What was built

Everything is in `experiments/moire/` and runs with `uv`. It is Python
prototype code, not part of `grmono`.

| Name | Idea | Source |
|---|---|---|
| `merge4_up`, `pixel`, `pixel_local` | The existing modes. `pixel_local` is a port that matches the Rust output to 1e-4. | `moire/baselines.py` |
| `bilinear` | Textbook bilinear demosaic, then the mono weights. A reference point, not a candidate. | `moire/baselines.py` |
| `A_carrier` | Additive Dubois-style demodulation of the three Bayer carriers. The two copies of C2 are blended per site by local calm. | `moire/carrier.py` |
| `A_ratio` | The same, but it demodulates colour **ratios**, `LP(u·s)/LP(u)`, then `L = u/(1+c·s)`. | `moire/carrier.py` |
| `B_diffusion` (`_D`) | A 3×3 binomial kills the exact carriers. Perona–Malik diffusion of the ratio products follows, gated by hue gradients. Seeded from A (or D). | `moire/diffusion.py` |
| `C_variational` | Fits `u = L·(1 + c1·s1 + c2·s2)` with total variation on hue and a light total variation on L. Solved by monotone gradient descent, from B. | `moire/variational.py` |
| `D_dehum` | Each row and column is an audio track, with the grid as hum at Nyquist. A log-domain Kalman/RTS smoother tracks it with jump re-lock, and row/column disagreement triggers a merge 4 fallback. | `moire/dehum.py` |

All of them share one identity, `v = L + C1·s1 + C2·s2` (`moire/cfa.py`), so
any carrier estimate turns into mono the same way. Five safety tests hold
for every method: clipped highlights, shadow noise, Bayer phase, the red
filter, and frame borders. 90 tests in all.

## Synthetic benchmark

Six 512² scenes are rendered at 4× and box-filtered to model the photosite
aperture: colour zone plate, text on colour, colour edges, small red lights
with glow, texture, and neutral detail. Each is scored at three noise levels
(none, ISO-like gain 4000 and 400) on seeds 2–4. B, C and D were tuned on
seeds 0–1 only ([`results/tuning.csv`](results/tuning.csv)). Full rows are
in [`results/bench.csv`](results/bench.csv).

Mean over every case (PSNR in dB; false detail is the fine-scale energy the
output has beyond the truth's, lower is better):

| Method | PSNR | Mid band kept | False detail | Time per 512² (8 jobs in parallel) |
|---|---|---|---|---|
| merge4_up | 29.7 | 0.38 | 0.65 | 0.001 s |
| pixel_local | 31.0 | −1.19 | 20.4 | 0.02 s |
| bilinear | 32.1 | 0.64 | 0.39 | 0.02 s |
| A_carrier | 31.7 | 0.37 | 3.85 | 0.08 s |
| A_ratio | 32.6 | 0.23 | 4.94 | 0.12 s |
| D_dehum | 30.8 | 0.53 | 0.68 | 0.5 s |
| B_diffusion | 32.7 | 0.54 | 1.68 | 0.26 s |
| B_diffusion_D | 32.8 | 0.52 | 1.89 | 0.7 s |
| **C_variational** | **33.7** | **0.61** | 1.13 | 58 s |

(`pixel` averages 37.5 only because it is exact on the neutral scene, 130 dB.
Everywhere else it is the worst.)

PSNR by scene:

| Method | Zone plate | Text on colour | Colour edges | Red light | Texture | Neutral detail |
|---|---|---|---|---|---|---|
| merge4_up | 20.2 | 22.5 | 40.9 | 47.3 | 31.0 | 16.5 |
| pixel_local | **31.2** | 14.1 | 25.4 | 47.5 | 36.9 | **31.1** |
| bilinear | 22.7 | **25.2** | 40.7 | 51.2 | 33.5 | 19.1 |
| A_ratio | 27.7 | 19.6 | 31.8 | 49.2 | **37.7** | 29.7 |
| D_dehum | 20.4 | 23.5 | 38.8 | 51.1 | 34.0 | 16.9 |
| B_diffusion | 26.2 | 23.7 | 36.9 | 50.1 | 35.0 | 24.4 |
| C_variational | 24.2 | 24.7 | **39.0** | **51.4** | 37.6 | 25.0 |

PSNR by noise level: with no noise C leads (36.4 against pixel-local's
35.7), and at gain 4000 C leads by 2.8 dB. At gain 400, which is heavy
noise, bilinear (29.7) edges out B (29.5) and C (29.2). Every candidate
beats pixel-local there (24.9) by 4–5 dB, because pixel-local multiplies
noise on weak channels.

### What each rung added

1. **Ratios, not differences.** Colour *differences* grow with brightness, so
   additive demodulation (A_carrier, the textbook approach) mistakes
   brightness detail for colour. Ratios stay constant under constant hue.
   That's why pixel-local's multiplicative gains work at all, and why
   A_ratio gains 4.6 dB over A_carrier on the zone plate.
2. **A narrow, edge-aware window (B).** At colour edges B is 5 dB better than
   A_ratio and 11.5 dB better than pixel-local, with a third of A_ratio's false
   detail and a seventeenth of pixel-local's. Tuning kept asking for *less* diffusion: 5 steps, κ at a quarter
   of the median hue gradient.
3. **Total variation on hue (C).** Hue may be piecewise constant with sharp
   boundaries. That buys a further 1 dB on average and the best results on
   colour edges and the red light. On a smooth ramp its false detail is about
   3e-9, against pixel-local's 2e-3.
4. **The wildcard (D).** In 1D, brightness detail at Nyquist and colour are
   genuinely indistinguishable. The row/column disagreement detector caught
   the zone plate but also ordinary texture, and the fallback blurred it.
   Its noise handling is the best of the lot.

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
  black dots. It looks best overall.
- **C** is clean but painterly on the night and shadow crops. Its light
  total variation on L, tuned on synthetic noise, smooths real grain away.
  That is a kind of invented detail too: invented smoothness.
- **D** looks like merge 4 with less noise: soft, with no artefacts.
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

- The scenes, the false-detail metric and the tuning objective (mean PSNR)
  are mine. Mean PSNR rewards the colourful scenes, which is why B and C
  were tuned toward narrow windows, at the cost of neutral detail (25 dB
  against pixel-local's 31).
- Timings are Python with 8 jobs sharing the CPU. Single-threaded, C is
  about 20 s per 512², roughly half an hour for a full frame. B is a
  handful of separable filters and explicit diffusion steps, so a Rust port
  should land within a small multiple of pixel-local's 1.1 s per frame.
  That is an estimate, not measured.
- Real-file quality is judged by eye on nine crops, with no ground truth.
- Clipped blocks fall back to merge 4 in every method, exactly as
  pixel-local does today.

## Recommendation and next experiment

1. **Port B to Rust as an experimental mode** (say `pixel-edge`). It is
   explicit (filters and a few diffusion steps) and has no solver. It removes
   pixel-local's two documented weaknesses, the grid around coloured lights
   and amplified weak channels, and invents far less detail at colour edges.
2. **Before that, try one hybrid:** a wide window (pixel-local's sigma) where
   hue is smooth and B's narrow window at hue edges, using B's own hue-edge
   conductance as the switch. The benchmark says that would take
   pixel-local's 31 dB on the zone plate and neutral detail together with
   B's 37–40 dB on edges. The tuning results show neither fixed width can
   do both.
3. **Keep D's noise model and log domain.** Feed its per-site trust into B's
   final step in place of the fixed `RATIO_TRUST` fade. That's the part of
   the wildcard that clearly worked.
4. **Park C.** It is the best on paper, but too slow, and its noise
   regularisation would need a real-sensor noise model before it could be
   trusted on real files.

## Reproduce

From the repository root, once per sample:

```bash
cargo run --release -p grmono --example dump_cfa -- <path>/R0000508.DNG experiments/moire/data
```

Then from `experiments/moire`:

```bash
uv run pytest
PYTHONPATH=. uv run python tune.py D B C D2 B2   # training seeds only
PYTHONPATH=. uv run python run_bench.py
PYTHONPATH=. uv run python run_real.py
```
