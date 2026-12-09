# The image as its own burst: single-frame mono from repeated patches

Dec 9, 2026 · branch `claude/moire-pattern-analysis-6f2d7c` · follows
[the moiré/PDE experiment](../../../experiments/moire/REPORT.md)

## Intent

The moiré/PDE experiment hit a wall that isn't about method. From one Bayer
frame, no *local* method can tell fine detail of constant colour from fine
colour change. Every method traded one error for the other, and the
wide/narrow hybrid tuned itself back into B (edge-aware diffusion).

The user asked for an aggressive re-imagining, with detail retention as one
goal among others, and one hard bound: **a single frame is all we can count
on, but anything within that frame is allowed.**

The idea: multi-frame super-resolution beats the Bayer limit because hand
shake shows each scene point through different colour filters. Most
photographs already contain that diversity *inside one frame*. Bricks,
leaves, window grids, letters, fabric weave and the two sides of a straight
edge repeat. When a patch recurs at an offset that is odd in x or y, or
fractional, the copy was sampled through different filters. Find the copies,
align them to a fraction of a photosite, and fuse their samples as a burst
pipeline would. Where a point has enough copies, its colour response is
measured, not guessed. Where it doesn't, fall back to B.

This is a research prototype in `experiments/moire/`, not a `grmono` mode.

## Goals, non-goals, anti-goals

Goals:

1. **Detail where single-frame methods guess.** On scenes with repetition,
   beat B's PSNR clearly (the target is ≥ 1 dB mean on the repetitive
   scenes) and approach pixel-local on constant-hue detail without
   pixel-local's invented detail at hue edges.
2. **Lower noise as a by-product.** Every fused copy is another
   measurement, so shadows should be cleaner than B at gain 400 and 4000.
3. **Honest confidence.** Each output site carries how much of it was
   measured (phase coverage) and how much was inferred. This becomes a
   diagnostic image on the contact sheets.

Non-goals:

- Rust port, full-frame speed. Minutes per 512² crop in Python is
  acceptable; per-frame practicality is estimated, not measured.
- Picking the mono filter after the shot (option 3). It may layer on later.
- Learned priors or training data (option 2).

Anti-goals (a failure even if PSNR goes up):

- **Cloning.** Copying detail that isn't there: a neighbouring letter's
  shape, one leaf's veins onto another, noise grain repeated as texture.
  Measured by false detail (must not exceed B's on any scene by more than
  10%) and by the near-repeat scenes below.
- **Patch seams or block structure** visible on the contact sheets or in
  the grid-of-error metric.
- **Worse than B where nothing repeats.** On the existing six scenes, mean
  PSNR within 0.2 dB of B.
- Breaking any of the five safety invariants (clipping, shadow noise,
  Bayer phase, red filter, borders).

## Constraints

- One DNG frame, through the existing `dump_cfa` path. No other input.
- The existing harness: `Cfa`, `mosaic`, metrics, `METHODS` registry, the
  invariant tests, tuning on seeds 0–1, benchmark on seeds 2–4 at three
  noise levels, the nine real crops.
- The clipped-block rule and mono weights stay as they are; the output is
  mono via the same `w·RGB` merge.

## Approaches

Three single-frame ways past the local limit were considered (a burst of
frames was ruled out by the single-frame bound):

1. **The image as its own burst (picked).** Explicit non-local patch
   matching and sub-photosite fusion. It adds measured information wherever
   the image repeats, is explainable (every output site can say which
   copies it used), and fails locally and detectably (low coverage → B).
2. **The image teaches itself.** A small network trained on this one frame
   to predict masked photosites. It uses the same repetition implicitly,
   but is slow, hard to explain, and its failures look plausible: the worst
   kind of invented detail.
3. **Pick the filter after the shot.** Mono weights chosen as a look, with
   a per-choice report of detail kept. Strong for tone, weak for detail; it
   doesn't attack the limit.

The user picked 1.

## How (my calls)

**Pipeline**

1. **Guide.** B's output is the matching guide: full resolution, little
   invented detail, no CFA pattern. After the first fusion the guide is
   replaced by the fused result and matching runs once more (two passes),
   so B's errors in ambiguous regions don't decide the matches alone.
2. **Matching.** For each reference patch (overlapping, on a regular
   stride), find the K best patches in a search window by a
   noise-normalised distance on the guide, allowing a per-match brightness
   gain (shading differs between copies). Then refine each match to a
   fraction of a photosite.
3. **Fusion.** Each match maps the matched patch's raw photosites, each
   with its own colour, onto the reference grid at fractional positions.
   Per colour channel, accumulate them with a kernel-regression (as in
   handheld multi-frame super-resolution), weighted by match quality and a
   per-sample robustness term. The reference's own photosites are included
   with full weight. The result is R, G, B per photosite, then mono via
   the existing weights in the white-balanced domain.
4. **Coverage and fallback.** Per site, coverage is how well the fused
   samples constrain the colour response there (effective R, G and B sample
   weights near the site). Blend fused and B by a smooth function of
   coverage; low coverage gives B exactly.
5. **Clip rule** applied at the end, as for every other method.

**Matching may find the reference patch itself and its even-offset
copies.** Those reduce noise but add no colour diversity; that's fine, and
coverage must not count them as diversity.

**Repeats with different colour** (same luminance pattern, different hue)
must not be fused as if they shared colour. The match model allows a gain
on brightness only; a hue mismatch shows as a residual and lowers that
match's weight.

**New synthetic scenes** (512², rendered at 4× and box-filtered like the
others, ground truth known), added to the benchmark beside the existing
six:

- `bricks`: a coloured brick wall with mortar, slight per-brick variation
  in shade, at a period that isn't a multiple of 2 photosites.
- `text_page`: repeated letters (several fonts' worth of glyphs drawn
  procedurally) on a tinted page, some coloured.
- `weave`: a fine periodic fabric pattern in two colours near Nyquist.
- `facade`: a grid of windows with frames and coloured blinds, with
  perspective so the period drifts.
- `near_repeat` (adversarial): glyphs that look alike but differ in one
  stroke, and a texture with random variation; the test of cloning.
- `hue_repeat` (adversarial): the same luminance pattern repeated in
  different colours.

**Scoring.** Everything the harness already measures, plus:

- the mean of the four repetitive scenes and of the six old ones, reported
  separately;
- false detail per scene against B, for the cloning anti-goal;
- a coverage image and a "copies used" image on each real contact sheet.

**Tests.** The five invariants apply to the new method. New unit tests:
an exactly periodic scene at an odd period is reconstructed to near-truth
(coverage high); a scene with no repetition gives B to within tolerance
(coverage ~0); a `hue_repeat` pair is not fused across hues; the
reference's own samples are reproduced at their sites when the copies
agree.

**Tuning** on seeds 0–1 as before, but with the objective changed (the
report's own recommendation): maximise mean PSNR subject to false detail no
more than 10% above B's, scene by scene.

- **B is frozen** at its current tuning. Every comparison is against that B;
  re-tuning B or C under the new objective is a separate experiment. (My
  call: a moving baseline would make every target move.)
- **The false-detail limit** is checked per scene, averaged over seeds and
  noise levels, with an absolute floor: allowed = max(1.1 × B, B + 0.01).
  Without the floor, 10% of B's 0.005 on neutral detail is inside
  seed-to-seed noise and tuning would collapse to "always B". (My call.)
  The same limit is the cloning anti-goal's pass/fail.
- **The adversarial scenes are held out.** `near_repeat` and `hue_repeat`
  are not in the tuning set, so they stay an independent test of cloning.
  (My call.)
- **Compute.** Tune on full 512² scenes, not crops: a crop holds fewer
  copies, and the crop-size trap already misled C once. Fix most knobs by
  hand from unit tests and one look at the data, and tune at most three
  (for example K, the match-quality scale, and the coverage curve) on a
  grid of about 12–20 settings, in parallel, within roughly an hour of
  wall time. (My call.)
- `tune.py`'s "best PSNR row ever" selection stays for the old methods; the
  new method's selection uses the constrained objective.

**Stopping rule (the user's decision).** If the first build misses its
targets (≥ 1 dB over B on the repetitive scenes, the false-detail limit,
within 0.2 dB of B on the old six), allow **one more round**: diagnose why
it missed, make one change driven by that diagnosis, re-tune and re-run.
Then write the report whatever the outcome. No further rounds; past one,
it becomes tuning to the benchmark.

## Left to the builder

- Patch size, stride, search window and K.
- Distance and sub-photosite refinement method (parabolic fit, Lucas–Kanade
  on the guide, or phase correlation).
- Kernel shape for the fusion, and the robustness term.
- The exact coverage measure and fallback curve.
- How to speed up the search (whole-window brute force is fine at 512² if
  it runs in minutes).
- Procedural details of the new scenes, within the descriptions above.
