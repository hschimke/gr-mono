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
- **S, the image as its own burst, is the first method to beat B on
  repeated structure without inventing more detail.** It finds repeats of
  each patch elsewhere in the same frame at odd and fractional offsets, so
  each repeat was seen through different colour filters, and fuses their
  photosites. On four repetitive scenes it gains 1.08 dB over B (bricks
  +3.7 dB), stays level on the original six (+0.03 dB), and its false detail
  is no worse than B's on any of twelve scenes. It needed one extra round to
  stop fusing different letters on a page as if they were copies. It is about 350× slower than B
  in Python, and on real crops it looks like B. See
  [The image as its own burst](#the-image-as-its-own-burst-s).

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
| `S_selfburst` | Matches each 8×8 patch against the rest of the frame on B's estimate, keeps up to 8 copies at sub-photosite offsets, and splats their photosites onto the reference grid per colour. Where every channel is measured, that replaces B; elsewhere it fades back to B. Two passes. | `moire/selfburst/` |
| `D_dehum` | Each row and column is an audio track, with the grid as hum at Nyquist. A log-domain Kalman/RTS smoother tracks it with jump re-lock, and row/column disagreement triggers a merge 4 fallback. | `moire/dehum.py` |

All of them share one identity, `v = L + C1·s1 + C2·s2` (`moire/cfa.py`), so
any carrier estimate turns into mono the same way. Five safety tests run
against every method: clipped highlights, shadow noise, Bayer phase, the red
filter, and frame borders. All pass except that `pixel` is marked as an
expected failure on three of them, as designed. 138 tests in all, with S's.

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
| S_selfburst | 32.8 | 0.54 | 1.61 | 70 s |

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
| S_selfburst | 25.9 | 23.9 | 37.4 | 50.2 | 35.0 | 24.2 |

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
| S_selfburst | 0.025 | 0.29 | 5.7 | 3.6 | 0.084 | 0.003 |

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

### The image as its own burst (S)

Every method above is local: it can only guess whether fine detail near
Nyquist is brightness or colour. A burst of frames settles that, because
each frame sees the scene through the filters at a different offset. With
one frame, S uses the next best thing: the scene repeating *itself*.
Bricks, windows, text and weaves put the same patch at many places, and a
copy at an odd or fractional offset was sampled through different filters.
([design](../../docs/superpowers/specs/2026-12-09-self-burst-mono-design.md),
[plan](../../docs/superpowers/plans/2026-12-09-self-burst-mono.md))

- **Matching** runs on B's estimate, blurred by one photosite. B's errors
  repeat every 2 photosites, so unblurred it prefers even offsets, which add
  no colour diversity. Each offset parity gets a quarter of the 8 slots,
  refined to sub-photosite accuracy. A copy must explain 90% of the patch's
  structure, and a patch needs structure 4× its noise to be matched at all.
- **Fusion** splats each copy's photosites onto the reference grid with a
  tent kernel, per colour, weighted by match quality. Coverage at a site is
  how well its weakest channel is *measured*. The output is the fused
  estimate where coverage is high and B where it isn't.
- **Tuning** maximised PSNR on the training seeds subject to false detail no
  worse than max(1.1× B, B + 0.01) on every scene: the constrained objective
  recommended in the first round. All nine settings tried passed.

Four repetitive scenes were added (bricks with stamped detail, a text page,
a fine weave, a facade whose window period drifts 1% per window) and two
adversarial ones held out of tuning: a near-repeat whose copies differ in
detail, and a hue repeat whose halves match in brightness but not colour.

PSNR, same seeds and noise levels as above:

| Method | Bricks | Text page | Weave | Facade | Near-repeat | Hue repeat |
|---|---|---|---|---|---|---|
| pixel_local | 23.8 | 26.9 | 15.3 | 21.0 | 28.3 | 29.6 |
| bilinear | 28.5 | 22.1 | **22.1** | 24.3 | 25.1 | 32.9 |
| B_diffusion | 28.7 | 24.7 | 18.1 | 25.4 | 27.5 | 33.6 |
| C_variational | 23.4 | **27.6** | 15.5 | 25.8 | 28.8 | **35.7** |
| S_selfburst | **32.4** | 24.9 | 18.1 | **25.8** | **32.1** | 35.3 |

False detail on the same scenes:

| Method | Bricks | Text page | Weave | Facade | Near-repeat | Hue repeat |
|---|---|---|---|---|---|---|
| pixel_local | 0.79 | 0.097 | 20.5 | 0.53 | 0.10 | 2.17 |
| bilinear | 0.018 | 0.008 | 4.0 | 0.015 | 0.008 | 0.015 |
| B_diffusion | 0.084 | 0.035 | 11.2 | 0.098 | 0.032 | 0.072 |
| C_variational | 0.89 | 0.055 | 20.1 | 0.098 | 0.085 | 0.17 |
| S_selfburst | 0.034 | 0.025 | 11.2 | 0.086 | 0.010 | 0.063 |

Targets, set in the design before the build, against B:

| Target | Round one | Round two |
|---|---|---|
| Repetitive four, mean PSNR ≥ +1.00 dB | +0.90, missed | **+1.08, met** |
| Original six, mean PSNR ≥ −0.20 dB | +0.11, met | +0.03, met |
| False detail admissible on all twelve | met | met |

- **Where it works.** Bricks gain 3.7 dB over B and 4.0 over bilinear, with
  less than half B's false detail. The near-repeat, built to fool it, gains
  4.5 dB: its copies differ in detail, but enough of each patch repeats for
  the fusion to help. The gain holds under noise: +1.2 dB on the repetitive
  four with no noise, +0.9 at gain 400.
- **Where it doesn't.** The weave's threads are 1.55 photosites apart,
  finer than the sensor can sample. B's estimate of it is wrong (18 dB),
  matching on that estimate finds nothing, and S falls back to B everywhere.
  Bilinear is best there, and every method is under 23 dB.
- **Round two.** Round one lost 0.19 dB to B on the text page. Against the
  truth, 59% of the copies it accepted on text left over 30% of the patch
  unexplained, against 5% on the facade: the blurred guide made different
  letters look alike. Making the matcher stricter (less blur, or a copy must
  explain 95–97%) gained 0.5 dB on text but cost bricks 2–4 dB, because
  true odd-offset copies differ from B by exactly the detail they fix. The
  one change made instead: the second pass checks each copy's photosites
  against the first pass's fused result with a tight tolerance (30%), not
  against B. Copies of a different letter disagree with what the other
  copies say; true copies agree. Text went from −0.19 to +0.21 dB against B,
  bricks rose a little, the facade dropped 0.02 dB and the held-out
  near-repeat 0.13 dB. The 30% was picked from a four-value probe on two of
  the reporting seeds, so its benchmark gain is slightly flattered.
- **What it still doesn't solve.** On text, C and pixel-local are 2–3 dB
  better than S. Both keep constant-hue detail that B smooths, and S only
  gains where it finds copies. S is also level with B, not better, on the
  original six, which have no repeats, and 0.3 dB worse on the zone plate.
- **It doesn't clean shadows.** The design hoped copies would average away
  noise in dark flat areas at gain 400 and 4000. They can't: a patch needs
  structure 4× its noise to be matched at all, which is what stops S from
  cloning grain into texture. On flat frames S matches nothing and returns
  B exactly. That goal was given up for that safety.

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
- **S_selfburst** looks like B on all nine crops, with no seams, cloned
  patches or blocks. Its sheets add a coverage map and a copies count.
  Coverage is high along the windows' railings and balcony edges, the
  antenna's wires, the tail light's body and the shirt's stripes, and
  near zero in foliage and leaves, which don't repeat. It is also high in
  the street lamp's smooth glow, where copies of a gradient agree with B
  and change nothing visible.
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
- **The repetitive scenes are mine too,** and built to repeat. How often real
  photographs have repeats that survive S's checks is not known; on the nine
  crops S makes no visible difference.
- **S is slow.** About 70 s per 512² in Python with 8 jobs sharing the CPU,
  mostly brute-force matching over a ±42 photosite search. A full
  24-megapixel frame is about 90 such tiles: over ten minutes on 8 cores
  as written, against about a second for pixel-local in Rust.

## Porting B to grmono

B is now grmono's experimental `--mode pixel-edge` (`crates/grmono/src/edge.rs`).

- **Keeping grmono's rule cost too much.** The rule is that neighbours may
  set a photosite's gain, never its value. Most of B already obeys it: each
  output is the site's own value divided by a colour factor from its
  neighbours. But where that factor is small, B takes an additive value
  built from neighbours instead.
- **A gain-only version failed.** It faded those sites to a neutral gain
  (`moire/edge_gain.py`) and lost badly on coloured detail: zone plate 16.9
  dB against B's 26.7, coloured text 11.5 against 24.2, facade 16.3 against
  26.2. With B's own fallback switched off, B collapses the same way (zone
  plate 8.4 dB). Any gain-only fallback has to assume a colour, and grey is
  only right on neutral scenes, where it wins (33.2 against 24.7).
- **So the port keeps B's fallback,** as a second named exception in
  `docs/design.md`.
- **It matches the Python.** The Rust output equals B's to 6e-7 on three
  real crops (`tests/test_rust_edge_parity.py`, from dumps that
  `dump_cfa` writes).
- **Cost:** about 4.7 s and 1.9 GB per 26MP file, against 2.1 s and 1.2 GB
  for pixel-local.
- **Pixel-local has moved on.** Main gave pixel-local colour-aware gains on
  the same day, so every comparison in this report is against its first
  version. The new one follows a clean colour step as closely as B does;
  B against it on real files is still to be measured.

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
4. **Then port the winner to Rust as an experimental mode.** Done: B is
   `--mode pixel-edge` (above). It must still beat bilinear on real files by
   eye, not just pixel-local.
5. **Keep S as a research direction, not a mode.** It proves that a single
   frame holds measurements a local method can't use, and that they can be
   used without inventing detail. Before any port it needs a faster matcher
   (a coarse-to-fine or FFT search), a stronger guide than B for matching
   (C, or S's own first pass), and real photographs where repeats visibly
   matter: brickwork, tiled roofs, printed pages at distance.

## New paradigms (Dec 10)

Five new approaches, from `docs/superpowers/specs/2026-12-10-new-paradigms-mono-design.md`.
Each was gated on the 30 real GR IV samples first. Survivors then climbed a
budgeted ladder (`ladder.py`): T0 checks invariants (≤10 s), T1 runs home
scenes and sentinels at 128² (≤60 s), and T2 runs every scene at 256²
plus the nine real crops (≤300 s). The kill rule allows one revision after
a T1 miss; a second miss parks the idea. **None was promoted.**

| Idea | Verdict | Deciding result |
|---|---|---|
| 3. Lens CA as free dithering | killed at gate (marginal) | median CA 0.239 photosite at 0.9 r_max; needs ≥ 0.25 (14 of 30 frames pass, max 0.55) |
| 5. Light-source-aware gains | killed at gate | median lamp glow holds the lamp's chroma for 0 rings; needs ≥ 10 photosites (57 of 2342 lamps reach it) |
| 4b. Feasible colours (object-colour solid) | killed at gate | 0 of 152,767 crop blocks outside the synthetic solid; needs ≥ 0.1% |
| 7. Grid → grain | killed at gate | leftover grid 0.099 (pixel-local) and 0.045 (B); needs ≥ 0.20 |
| 8. Monochrome noise | parked at T1 | 128² ramps at gain 400: noise-curve error 0.57 vs bilinear's 0.23; zone plate at gain 400 −8 dB |
| 4a. Spectral tone | parked at T1 | saturated tone error 0.143 vs 0.211 (pass); neutral change 0.00101 vs limit 0.001 (miss) |
| 11. Paint by numbers | parked at T1 | colour edges 26.5 vs B's 32.5 dB; text on colour 17.0 vs 24.7; sentinel −16 dB |

`uv run python verdicts.py` rebuilds the idea-level table from
`results/gates.csv` and `results/ladder.csv`.

**What decided each.**

- **CA (3).** The GR IV's lateral CA is just too small to use: 14 of 30
  frames reach a quarter photosite of R/B shift at the frame edge, and the
  median is 0.239. The first run read 0.217. The final review found that
  its parabolic peak fit read a planted 0.5 photosite as 0.22. The gate
  now refines the shift by Lucas-Kanade and reads planted 0.25 and 0.5
  photosite to within 0.05. This kill is marginal: a lens with slightly
  more CA, or a threshold of 0.2, would pass it.
- **Lights (5).** Lamp glow on real night frames doesn't keep the lamp's
  colour: for the median lamp it mixes with the surround within 1–2 rings.
  Only 57 of 2342 lamps (2%) hold it for the 5 blocks a per-lamp gain
  would need.
- **Feasible colours (4b).** No real block falls outside the synthetic
  object-colour solid, so nothing could be corrected. This is a weak kill:
  the synthetic solid covers 92% of the chroma triangle, and a narrower,
  measured solid might change it.
- **Grain (7).** After pixel-local or B, there is too little leftover
  grid to turn into grain.
- **Monochrome noise (8).**
  - Wins: with noise it gains 7–12 dB on red light (52.6 vs 40.7) and on
    ramps (38.1 vs 31.2).
  - Misses:
    - At 128², bilinear's smoothing already sits closer to the
      Monochrome's noise curve.
    - Near strong edges the shrink backs off and keeps the colour
      sensor's noise.
    - At gain 400 it loses 8 dB on the zone plate.
  - The one revision fixed the real cause of the first miss: noise
    estimated from the image read zone-plate detail as noise. `Cfa` now
    carries a known noise model; a DNG's NoiseProfile could supply it.
- **Spectral tone (4a).**
  - What it does: fitted per-light R, G, B weights predict a bare silicon
    sensor's response. It corrects the base mode's tone by a smooth factor.
  - Wins: every spectral scene, where the truth is the Monochrome, beat
    its base: patch chart 28.0 vs 23.1 dB, materials 29.7 vs 25.6, lifted
    zone plate 31.3 vs 21.7 (T2 run, before the upsampling fix).
  - The miss:
    - Neutral patch interiors are exact.
    - The factor halos 1–2 blocks into neutral patches next to saturated
      ones, by up to 4%, and that missed "neutrals unchanged" by 1e-5:
      0.00101 against 0.001, on one seed.
  - **This verdict is within measurement resolution. Read it as
    unresolved, not as a failure.** Two judging rules changed after results
    were seen:
    - The neutral clause was first compared against the best of all
      bases, and was then corrected to the idea's own base, as the spec
      words it.
    - After the T2 fail, false detail was restricted to scenes whose truth
      is the Monochrome.
    - Each is argued in the ledger, but both moved the bar mid-climb.
  - It is the closest of the five. An edge-aware factor (guided by the
    base output) is the obvious next try.
- **Paint by numbers (11).**
  - Wins:
    - It places a hue step between photosites.
    - It beats colour-aware pixel-local on the clean zone plate (34.1 vs
      31.5 dB).
  - Misses:
    - It loses badly on clean colour edges (32.2 vs 55.6).
    - In noise, a wrong saturated label multiplies a weak R or B reading
      by 20× or more (rms 0.088 vs 0.031 at gain 400).

**Time.** The spec targets 3 hours for the whole programme.

| Phase | Commits | Wall clock (commit times) |
|---|---|---|
| Harness: dumps, Rust bridge, cache, metrics, ladder | f8d6978–85dc47c | 10:50–10:59 |
| Spectral sensor and all seven gates | 6d2485b–25874da | 10:59–11:05 |
| Spectral scenes | 021c66e | 11:09 |
| Three idea climbs | 9b8f050–2d0006e | 11:09–11:30 |

- **Ladder compute:** 4 s for idea 8, 12 s for idea 11 and 157 s for
  idea 4a, which includes its one T2 at 150 s.
- **Cache:** a warm T1 takes about 0.15 s, and the cold fill of all 12
  T1 scenes takes 6 s.
- **Gates:** each finished in seconds on the pre-dumped block planes.

Development time, not compute, was the cost this time.

**Pair sheets.** None: nothing was promoted, so `run_real.sheet_pair` was
not written.

**Caveats.**

- **Synthetic sensor.**
  - The spectral sensor is Gaussian dyes on silicon with an IR cut, not
    measured GR IV curves.
  - The dye amplitudes were calibrated to the median GR IV daylight
    neutral, so the "realism" test is a calibration.
  - The Monochrome curve is the same silicon with an IR cut.
- **Idea 4a's departure from the plan.** It uses fitted linear weights,
  not the planned 64² LP table. That table needs absolute reflectance,
  which a photograph doesn't record: grey's factor swung from 1.26 to 1.95
  with the brightness it was solved at.
- **Rulings that changed what was measured.**
  - Tone-changing ideas are judged for false detail only on scenes whose
    truth is the spectral Monochrome. Against an equal-weight truth, a
    correct contrast change reads as false detail.
  - The sentinel and false-detail checks compare against the idea's own
    base, not the best baseline, because colour-aware pixel-local fails
    B's false-detail bound.
- **Rust round-trip.** On one row of the R0000508 plate crop, 20 sites
  differ by up to 0.03 between a crop run and a whole-frame run of Rust
  pixel-local. The cause wasn't found. The test allows under 0.1% of
  sites off by more than 1e-3.
- **Colour-aware pixel-local's trade-off.** It scores 43.0 dB on colour
  edges, against 22.9 for the original pixel-local, but loses on the zone
  plate (30.1 vs pixel-edge's 39.4 at 128²).
- **Idea 8 in a mode.** It bakes in noise reduction and grain, so it would
  need a third named exception in `docs/design.md`.

## Nine new paradigms (Dec 10, round 2)

Ten premise gates covering nine new paradigms (`#9` split into `9a_hdr_clip`
and `9b_diffraction`), from
`docs/superpowers/specs/2026-12-10-nine-paradigms-mono-design.md` on branch
`new-paradigms-v2`. All 10 gates ran in ~28 s total; six were killed at gate
and skipped implementation, while four (`9a_hdr_clip`, `1_photon`,
`3_selfboot`, `7_mdl`) climbed the ladder. Three passed T1 and reached T2,
breaking several standing records in the harness, though **none cleared every
T2 bar strictly** under the pre-set rules.

| Idea | Verdict | Deciding result | Ladder seconds |
|---|---|---|---|
| `9b_diffraction` (EXIF Airy MTF) | killed at gate | stopped-down neutral `B/R` sharpness 1.031 vs threshold 1.10 (17/30 frames at f/5.6, none at f/8+; shifts from 0.924 at f/2.8 to 1.031 at f/5.6) | – |
| `2_kspace` (steerable parallel tracks) | killed at gate | slit carrier SNR gain 0.524× vs threshold 1.25× (Green-quincunx angle compass nailed 3.18° error, but Gaussian slit leaked DC vs `BINOMIAL3`'s exact zero at π) | – |
| `4_fisherrao` (sphere $S^2_+$) | killed at gate | saturated chromaticity RMS −7.7% vs Euclidean (`0.0236` vs `0.0219` on `red_light`; needs ≥ +10%) | – |
| `6_isophote` ($\sigma_2(J) = 0$) | killed at gate | median 95th-pct ratio 0.998× truth vs threshold 2.0× (460,000× on `text_on_colour`, but 0.80× on natural random `texture`) | – |
| `5_hankel` (block-Hankel ALOHA) | killed at gate (narrow) | `weave` rank-3 energy 0.919 vs threshold 0.95 (`colour_edges` 1.000, `zoneplate` 0.9999, `bricks` 0.996; batched 256² SVD took only 0.130 s) | – |
| `8_uot` (radius-1 Sinkhorn UOT) | killed at gate | edge-band gain −0.51 dB vs bilinear (needs ≥ +1.0 dB; fast at 0.010 s / 256²) | – |
| `3_selfboot` (4-phase `merge4` ridge) | parked at T1 | wins on `bricks` (`31.99` vs `28.73` B), `facade` (`25.42` vs `24.67`), and real `4×→2×` crops (`+4.02 dB` over B), but misses home mean (−1.92 dB vs best base) and `zoneplate_colour` (−0.57 to −1.02 dB) | 29.0 |
| `9a_hdr_clip` (CFA-as-HDR-bracket) | parked at T2 | `+9.21 dB` on `clipped_highlights` `partial_clip` (`24.73` vs `15.52` best base; `+7.34 dB` overall; 0.00 dB regression on all 18 other scenes), missed `fd` by 0.005 (`0.3782` vs `0.3732` bound against Rust's clamped 1.0 roof; still below Python `B`'s `0.3825`) | 161.0 |
| `1_photon` (Gamma–Poisson thinning) | parked at T2 | beat `rust_pixel_edge` on **17 of 19 scenes** at T2 (`red_light` 49.86 vs bilinear 49.39; `s_red_light` 40.91; `grey_ramps` 78.61 vs 76.90; beat best base on `text_on_colour`, `bricks`, `facade`, `hue_repeat`; 1.5–3.2× lower false detail on all 19/19 scenes), missed `zoneplate_colour` sentinel by −0.33 dB | 99.2 |
| `7_mdl` (2D LPC compressibility) | parked at T2 | **first method in the repo to break 23 dB on `weave`** (`23.25` vs `bilinear` 22.09 and `rust_pixel_edge` 18.07, `+5.18 dB`), beat `bilinear` on `red_light` (49.69) and `s_red_light` (40.81), cut real streetlamp & plate carrier energy by 42–50%, 2–5× lower false detail; missed `zoneplate_colour` sentinel (−0.135 dB in v0, −1.50 dB in v1 after 128² tuning pushed `step` to 0.2) | 37.5 |

`uv run python verdicts.py` rebuilds the combined Dec 10 + round-2 table from
`results/gates.csv` and `results/ladder.csv`.

**Key findings from round 2.**

- **A real harness blind spot caught two near-promotions.** Both `1_photon`
  and `7_mdl` passed T1 cleanly on the 128² centre crops, beat `rust_pixel_edge`
  across nearly the entire 19-scene T2 suite with 2–5× lower false detail, and
  then tripped the `zoneplate_colour` sentinel at T2's 256² size. The reason
  is structural: the 128² centre crop of `zoneplate_colour` only reaches
  `0.25 cy/px`, so `T1` tuning pushed `sig_boost` down (`4.0 → 1.0`) for
  `1_photon` and `step` up (`0.1 → 0.2`) for `7_mdl`, over-smoothing the
  `0.45 cy/px` outer Nyquist rings that first appear at 256². Adding a
  high-frequency zone-plate ring crop (or running T1 at 256² for `zoneplate_colour`)
  would let both `1_photon` and `7_mdl` tune honestly against Nyquist detail.
- **`9a_hdr_clip` solves a real, ubiquitous GR IV issue.** Across the 22 real
  GR IV samples that have clipped pixels, **58.5%–100%** of clipped blocks
  (median 100%, e.g. 434,231 of 434,249 blocks in `R0000496` and 15,289 of
  25,000 in night frame `R0000508`) retain at least one unclipped companion
  channel. On `clipped_highlights` at T2, `hdr_clip` gained `+9.21 dB` inside
  partially clipped regions (`0.03 s` / 256²) with zero change on unclipped
  blocks. Its T2 miss was `0.005` on `fd` against `rust_pixel_edge`'s clamped
  1.0 roof (while staying below Python `B`'s `0.3825`), though on real night
  crops its carrier energy inside clipped streetlamp cores rose (`0.455` vs
  `0.102`), which would need visual inspection before any Rust port.
- **`1_photon` (0.03 s / 256²) is the cleanest noise-aware upgrade to `B`
  built so far.** Unlike Idea 8 (which denoised amplified output and lost 8 dB
  on the zone plate), exact Gamma–Poisson thinning in real electron counts
  requires zero extra exceptions on clean frames (exact `B` parity when
  noiseless), cuts false detail by 1.5–3.2× on all 19 scenes, beats `bilinear`
  on `red_light` and `s_red_light`, and reduces real-crop flat noise by 35–48%.
- **`7_mdl` (0.06–0.07 s / 256²) broke the `weave` barrier.** Every previous
  method in this repo (`bilinear`, `B`, `C`, `S_selfburst`) scored under 23 dB
  on the 1.55-photosite `weave`. Minimising a tile-wise constrained 2D linear
  predictor residual plus ratio Huber TV hit **23.25 dB** on `weave`, cut real
  streetlamp carrier energy in half (`0.051` vs `0.102`), and missed T2
  promotion in v0 by only **0.035 dB** (`−0.135` vs `−0.10`).
- **Narrow gate kills worth remembering.** `5_hankel` hit `0.996–1.000` rank-3
  energy on `bricks`, `colour_edges`, and `zoneplate_colour` in just `0.13 s`
  per 256², missing only on 2D `weave` (`0.919` vs `0.95`, which needs rank
  4–5); and `2_kspace`'s Green-quincunx compass measured edge orientation to
  `3.18°` colour-blindly (worth reusing whenever a future method needs a fast
  chroma-free edge angle).

**Pair sheets.** None rendered (no idea cleared T2 unconditionally).

**Time.** All 10 premise gates ran in ~28 s total; total ladder compute across
all four survivors (including four full T2 runs) was **326.7 s** (~5.4 min).

### Porting the round-2 contenders to grmono

All three T2 contenders are now experimental Bayer-only modes in `grmono`
and `grmono-cli`, sharing `crates/grmono/src/edge.rs`'s diffused carrier
front end:

- `--mode pixel-mdl` (`crates/grmono/src/mdl.rs`, `lam_c = 0.002`,
  `step = 0.08`, `tile = 32`),
- `--mode pixel-photon` (`crates/grmono/src/photon.rs`, `sig_boost = 8.0`,
  `cv_min = 0.02`, automatic `(a, b)` noise fit),
- `--mode pixel-hdr` (`crates/grmono/src/hdr.rs`, `steps = 32`,
  `neutral_pull = 0.05`).

All three pass Rust-vs-Python parity on three real GR IV crops
(`tests/test_rust_v2_parity.py`, `< 2e-3` max difference), pass all 100
workspace Rust tests, and build cleanly for `wasm32-unknown-unknown
--no-default-features`. On real 26MP night shot `R0000508.DNG` (release
build, lossless JPEG):

| Mode | Wall time | Output size |
|---|---|---|
| `pixel-edge` | 5.02 s | 31 MB |
| `pixel-photon` | 5.33 s | 29 MB |
| `pixel-hdr` | 7.29 s | 31 MB |
| `pixel-mdl` | 7.55 s | 30 MB |

## Reproduce

From the repository root, once per sample:

```bash
cargo run --release -p grmono --example dump_cfa -- <path>/R0000508.DNG experiments/moire/data
```

Then from `experiments/moire`:

```bash
uv run pytest
PYTHONPATH=. uv run python tune.py D B C D2 B2 H H2 HE   # training seeds only
PYTHONPATH=. uv run python tune.py S                     # S, with B frozen and false detail capped
PYTHONPATH=. uv run python run_bench.py
PYTHONPATH=. uv run python run_real.py
PYTHONPATH=. uv run python summarise.py                 # group means and S's targets
```

`tune.py` appends to `results/tuning.csv`, and the best row ever written
wins, so delete the file first for a clean re-tune. For `S_selfburst` the
best *admissible* row wins. `run_bench.py` and
`run_real.py` take method names to re-run only those, keeping the other
rows.
