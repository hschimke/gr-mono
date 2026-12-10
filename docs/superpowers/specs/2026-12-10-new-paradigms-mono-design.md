# New paradigms for full-size mono: physics, light, labels and grain

Dec 10, 2026 · follows [the moiré/PDE experiment](../../../experiments/moire/REPORT.md)
and [the image as its own burst](2026-12-09-self-burst-mono-design.md)

## Intent

Every full-size mode so far does the same thing: look at nearby photosites,
guess the colour, divide it out. Pixel-local, pixel-edge (B), the hybrid and
self-burst differ only in the shape of "nearby". They all fail at the same
wall: near Nyquist, one frame can't tell fine brightness detail from fine
hue change, and no local switch can either (the hybrid tuned itself back
into B).

This spec tries five ideas that leave that frame instead of reshaping the
window. Each one gets its leverage from somewhere new:

| # | Idea | Where the new information or leverage comes from |
|---|---|---|
| 3 | Lens CA as free dithering | The lens: lateral chromatic aberration is a known sub-photosite shift between colour planes |
| 4 | Spectral inversion in the object-colour solid | Physics: only some colours can exist, and a mono sensor isn't R+G+B |
| 5 | Light-source-aware gains | The light: under narrowband light the filter grid collapses to fixed gains |
| 7+8 | Grain, not grid | The goal: turn leftover periodic error into grain, and give the output a Monochrome's noise |
| 11 | Paint-by-numbers | The prior: colour as a few global materials with local labels, not a continuous field |

The numbers are the brainstorm's. Ideas 1, 2, 6, 9, 10 and 12 are out of
scope here.

**The second half of this spec matters as much as the first.** The
2026-12-09 experiments took far too long (see
[Why yesterday was slow](#why-yesterday-was-slow)). Evaluation here is
designed around a hard time budget. An idea that can't be judged inside its
budget is simplified or killed, not run longer.

This is a research prototype in `experiments/moire/`, not a `grmono` mode.

## Goals, non-goals, anti-goals

Goals:

1. **A verdict on each of the five ideas**: promoted, parked or killed, with
   the number that decided it. A quick, well-founded kill is a good outcome.
2. **Fast evaluation as a deliverable in its own right**: a tiered harness
   that answers "is this idea worth more time?" in under a minute, reused by
   every later experiment.
3. Any idea that is promoted beats the best current mode on its home scenes,
   does no harm elsewhere, and invents no more detail than B.

Non-goals:

- Rust ports or `grmono` modes. Porting is a separate step after a
  promotion, as with B.
- Full-frame timings. Cost is held to a per-crop budget (below).
- Tuning to the last 0.1 dB. Coarse settings that pass or fail clearly are
  enough for a verdict.

Anti-goals (a failure even if PSNR goes up):

- Inventing detail: false detail above max(1.1 × B, B + 0.01) on any scene,
  the same admissibility rule self-burst used.
- Breaking the five safety invariants the harness already checks.
- **Evaluation runs that block the session.** Anything expected to take
  more than 2 minutes runs in the background, and nothing gets a full
  benchmark until it has passed the cheaper tiers.

## Why yesterday was slow

From the commit times and the harness:

| Stretch | Wall time | Where it went |
|---|---|---|
| Moiré experiment (A–D, H) | about 5 h | Full grid sweeps (D: 144 combinations, each on every scene × seeds × noise levels), then grid *extensions* when the best sat on an edge, then a re-tune after the frozen-defaults bug |
| Self-burst | about 4.7 h | 70 s per 512² crop in Python. A 9-setting sweep on full 512² scenes (×6 scenes × 2 seeds × 3 noise levels), a full benchmark, then a second round with another sweep and benchmark |
| Benchmark | each run | Every method, scene, seed and noise level, about 1,400 rows, recomputing baselines each time |

The root causes, each fixed below:

1. **No cheap tier.** The first real number for an idea came from a full
   sweep or a full benchmark.
2. **Baselines recomputed every run.** B, bilinear and pixel-local outputs
   never change between runs, yet they were recomputed each time.
3. **Grid search by default**, with extensions when the best sat on an edge.
4. **No kill rule.** Nothing said in advance what result ends an idea, so a
   miss led to another round.
5. **Slow methods were run as written.** Self-burst's brute-force search was
   accepted at 70 s per crop instead of being cut to fit a budget.
6. **Everything run on everything.** Each idea has a few scenes where it
   should win; the rest only need a do-no-harm check.

## Evaluation design (the budget)

### The ladder

Every idea climbs these tiers in order. It moves up only by passing the
tier below, and the budgets are wall-clock limits the harness enforces:
past the limit it stops the run and records it as a failure.

| Tier | Budget | What runs | Answers |
|---|---|---|---|
| **G: gate** | ≤ 2 min, once | A measurement on real files or the existing data, before any method is built | Is the effect this idea needs actually there? |
| **T0: smoke** | ≤ 10 s | The idea on 3 tiny scenes (64²), the five invariants | Does it run, and is it safe? |
| **T1: screen** | ≤ 60 s | The idea's home scenes plus the sentinel set, 128² crops, 1 seed, no noise and gain 400 | Does it win where it should, without harm elsewhere? |
| **T2: confirm** | ≤ 5 min, in the background | Every scene, 256² crops, seeds 2–4, three noise levels, plus the real-crop panel | Does the T1 result hold on the reporting seeds? |

**The sentinel set**, for the do-no-harm check, is three scenes that
together catch most regressions: zone plate (constant-hue detail), colour
edges (hue steps) and red light (weak channels).

**Kill rules, set before each idea runs.** Each idea below states its gate
threshold and its T1 bar. A miss at T1 gets at most **one** revision. A
second miss parks the idea, with the numbers, in the report.

### Cost budget per method

A method must run on a 256² crop in **≤ 1 s** of single-threaded,
vectorised Python (numpy or scipy). A method over budget is simplified, for
example by searching less, solving on a coarser grid or using a lookup
table, rather than given more time. Self-burst's 70 s per 512² crop would
not have been allowed.

### Caching

- The mosaics, ground truths and baseline outputs (bilinear, B, the first
  pixel-local, self-burst) are computed **once** per scene, seed, noise
  level and crop size, and stored as `.npy` under
  `experiments/moire/cache/`. The key is a hash of the scene code, the
  parameters and the method's source file, so a code change invalidates
  only its own entries. `cache/` is gitignored.
- **Current Rust modes as baselines.** Add a small `grmono` example,
  `cfa_npy`, that reads a CFA `.npy` and writes each mode's output as
  `.npy`. Colour-aware pixel-local and pixel-edge then join the baselines
  at Rust speed. This also closes a gap in the report: colour-aware
  pixel-local has never been measured in the harness.

### Tuning

- At most **two** parameters per idea, and at most **12** evaluations, all
  on T1.
- Use successive halving: try 6 settings on T1's home scenes, keep the best
  2, then check those on the full T1.
- If the best sits on a grid edge, the idea gets **one** extension of at
  most 4 settings.
- The objective is self-burst's constrained rule from the start: best PSNR
  among admissible settings.

### Real files

- The nine real crops are dumped once into the cache.
- At T2 the harness computes the real-file numbers that need no ground
  truth: the carrier-band energy of the output and its noise level.
- **Contact sheets are rendered only for promoted ideas**, as one sheet per
  crop with the idea next to the best baseline, not every method.

### How runs are driven

- T0 and T1 run in the foreground. T2 and any gate over 30 s run in the
  background, and the session works on the next idea meanwhile.
- One harness entry point, `experiments/moire/ladder.py <idea> <tier>`. It
  prints one table and appends one row to `results/ladder.csv`: idea,
  tier, settings, home-scene PSNR against the best baseline, the worst
  sentinel change, the worst false-detail ratio, wall time, and pass or
  fail.
- The five ideas are independent after the shared groundwork. Each is a
  module, with its own home scenes, gate and kill rule.

## Shared groundwork

Built once, first, and only as far as the surviving ideas need it.

### Spectral scenes (needed by 4, 5 and 8; useful to 3 and 11)

The current scenes are RGB, so they can't represent a narrowband light, a
spectral mono target or a mono sensor's photon count. The renderer adds
spectra without downloading any data:

- **Reflectances**: a smooth basis over 400–700 nm (8 raised-cosine bumps),
  with weights clipped so reflectance stays within [0, 1]. Existing RGB
  scenes are lifted to spectra by a fixed smooth RGB-to-reflectance map, so
  every old scene still works.
- **Lights**: blackbody at 6500 K and 2856 K (Planck's law); sodium
  (Gaussian at 589 nm, FWHM 5 nm); white LED (a 450 nm peak plus a broad
  phosphor band); a red LED (630 nm, FWHM 20 nm).
- **Sensor**: Gaussian approximations of a modern Bayer sensor's R, G and B
  responses, times an IR cut at 680 nm. The **mono target** is the bare
  silicon response times the same IR cut, not R+G+B. The parameters are
  checked by one cheap realism test: under 6500 K, the synthetic camera's
  white-balance ratios should land within 10% of the GR IV samples' median
  AsShotNeutral.
- **Noise**: Poisson shot noise plus Gaussian read noise, from photon
  counts. The mono sensor's counts come from its own response, so the
  mono-noise ground truth falls out of the same renderer.

The ground truth for the spectral scenes becomes the spectral mono value.
The baselines are re-cached once against it.

### New scenes

- **Night street (5)**: dark surfaces, clipped lamps with a scattered glow
  (the lamp spectrum through a wide PSF), one sodium lamp and one white
  LED, plus a red tail light.
- **CA chart (3)**: neutral fine detail (a Siemens star and text) placed at
  radii from 0 to 1, rendered with a per-channel radial magnification.
- **Materials (11)**: 5–12 materials with sharp boundaries, fine brightness
  texture inside each material, and one slow gradient region as the hard
  case.

## The ideas

Each idea lists: the insight, the gate, what gets built, its home scenes,
the T1 bar, and its cost risk.

### 3. Lens CA as free dithering

**Insight.** The GR IV's DNGs carry no opcode lists, so lateral chromatic
aberration is uncorrected in the raw. The R and B images are slightly
magnified relative to G, by an amount that grows with radius. That gives
two effects:

- **A confound.** Every estimator assumes the colour planes line up. In the
  outer frame, a colour edge in R lands a fraction of a photosite away from
  the same edge in G. The estimators read that as a hue change, which
  leaves grid at edges.
- **Free information.** In neutral fine detail, R and B sites sample the
  scene at known positions off the nominal grid.

The mono target includes the lens's CA too: a Monochrome sees every
wavelength through the same lens. So the aim is to **model** CA in the
estimator, not to remove it from the output.

**Gate (≤ 2 min, on the samples).** Measure the radial scale of the R and B
planes against G on merge-4 planes, by phase correlation in rings, on the
30 GR IV samples.

- **Kill** if the shift in the outer 20% of the radius stays below 0.25
  photosite on most frames.
- Record how it varies with aperture and focus distance, from the EXIF.

**Build.**

- Fit a per-file radial model with 2 parameters per channel, from the frame
  itself.
- Give it to B's and pixel-local's colour estimates as a per-channel warp:
  colour is estimated in CA-aligned coordinates and mapped back.
- Variant: use the shifted sample positions in self-burst's existing tent
  splatting, as extra phases.

**Home scenes.** The CA chart, plus colour edges with CA applied.

**T1 bar.** At least +0.5 dB over the best baseline in the outer half of
the CA chart, no change of more than 0.05 dB at the centre, and the
sentinels within −0.1 dB.

**Cost risk.** Low: the fit is a few FFTs, and the warp is one resample per
colour plane.

### 4. Spectral inversion inside the object-colour solid

**Insight.** Two separate claims, gated separately.

**(a) The mono target.** A Monochrome sensor's response is not
`wR·R + wG·G + wB·B`. If natural spectra project differently onto the bare
silicon response than onto any fixed RGB weighting, then merge 4 and every
mode built on it have the wrong *tones* for saturated colours. Detail
isn't the issue here.

**(b) Feasible colour.** Reflectance lies in [0, 1] and light is positive,
so the colours a given light can produce form a convex region. Noisy
neighbourhood estimates, especially for weak channels, often fall outside
it. Projecting them back in should cut the black dots and amplified noise
without B's additive exception.

**Gate for (a) (≤ 30 s, synthetic).** Over 10,000 random smooth
reflectances under each light, compare the spectral mono value with the
best-fitting RGB weighting.

- **Kill (a)** if the 99th-percentile error is under 2% of the value. A
  fixed weighting is then good enough.
- Otherwise, record which colours are off. Saturated red and deep blue are
  the expected ones.

**Gate for (b) (≤ 2 min, real crops).** Run the current pixel-local and B
on the cached real crops, and count photosites whose implied colour is
outside the feasible region for the file's light, estimated from
AsShotNeutral.

- **Kill (b)** if under 0.1% of sites are outside.

**Build, compiled down to lookup tables so it costs nothing at run time.**

- Colour is scale-free, so everything is a function of 2D chromaticity.
- Offline, for each light, tabulate on a 256² chromaticity grid:
  - the nearest feasible chromaticity (projection);
  - the spectral mono value per unit brightness at its midpoint;
  - the interval of mono values that every feasible spectrum allows (lo,
    hi).
- At run time, the estimator's colour goes through the projection table,
  and the gain comes from the mono-value table instead of from fixed
  weights.
- The red filter becomes a real filter curve (Wratten 25 approximated)
  inside the same tables.

**Home scenes.** Red light, colour zone plate at gain 400, and a saturated
patch chart.

**T1 bar.**

- (a) improves *tone* error on saturated patches against the spectral
  truth, measured on a merge-4-size output so detail doesn't count, with
  neutrals unchanged.
- (b) cuts false detail on red light by at least 30% against pixel-local,
  with PSNR not below B.

**Cost risk.** Low at run time (table lookups). Building the tables is
offline, budgeted at 1 minute per light.

### 5. Light-source-aware gains

**Insight.** Under a narrowband light, every object has the light's
colour. The filter grid then collapses into one fixed gain per channel, and
plain pixel mode is exact there: full resolution and no grid. A lamp's glow
is the lamp's own light scattered by flare and haze, so its colour is the
lamp's, not the objects'. Today we estimate colour photosite by photosite
in exactly the region where it is one known constant, and that is where
night frames go wrong.

**Gate (≤ 2 min, on the night samples).** Find clipped lamp cores on the
night frames. In rings around each core, measure the merge-4 chromaticity
spread in the unclipped glow.

- **Kill** if the glow's chromaticity spread is not tight (under 0.05 in
  log ratio) out to at least 10 photosites beyond the clip on most lamps.
- That tight region is where a single gain would beat today's estimators.

**Build.**

1. Find clipped cores, as connected regions of clipped blocks.
2. Estimate each lamp's chromaticity robustly (median) from the first
   unclipped rings.
3. Give every site a soft membership for each lamp, from:
   - how closely its *smoothed* chromaticity matches the lamp's;
   - how much the glow dominates its brightness (decaying with distance
     from the core).
4. Blend the gain: `k = Σ m_j·k_lamp_j + (1 − Σ m_j)·k_base`, where the base
   is pixel-local or B.
5. Optional, global: if one narrowband light dominates the whole frame
   (sodium street scenes), detect it from the frame's chromaticity
   histogram and use its gain everywhere it fits.

**Home scenes.** The night street scene, red light, and the real
tail-light and street-lamp crops.

**T1 bar.**

- At least +1 dB over the best baseline inside the glow regions of the
  night street.
- Carrier-band energy in the glow at least halved on the two real crops.
- The sentinels within −0.1 dB.

**Cost risk.** Low: labelling connected components, a few ring medians and
one blend.

### 7 + 8. Grain, not grid

The two halves are evaluated together, because their success is one
question: does the output *look like a Monochrome file*?

**7: scramble the leftover grid into grain.** A periodic 2×2 error is far
more visible than the same energy as broadband noise. Two cheap ways to
break the period:

- **Phase-scrambled block grids.** Pixel-local's blocks are aligned to the
  CFA at offset (0, 0). The same method on block grids at the other three
  offsets gives four estimates whose errors have different phases.
- **Estimator dithering.** Choose or blend between pixel-local and B per
  site with a fixed blue-noise mask.

The mask is a fixed tile seeded from a constant, so output is
deterministic.

**8: give the output a Monochrome's noise.** A bare sensor collects more
photons per site than a filtered one. So the preview's noise should be the
Monochrome's, not the colour sensor's.

- Fit the GR IV's noise model (shot-noise gain and read noise per ISO) from
  the samples, using variance against mean in flat regions.
- From the spectral renderer, get the ratio of mono to filtered photon
  counts.
- Propagate the noise model through the estimator's gains to predict the
  output's noise at each site, `σ_out`. Then do one of the following:
  - where `σ_out > σ_mono`, shrink by the difference with a known-variance
    denoiser (a light wavelet shrink is enough at this stage);
  - where `σ_out < σ_mono`, add the missing noise as Poisson-like grain.
- The aim is **variance matching**, not denoising for its own sake.

**This breaks a grmono anti-goal.** `docs/design.md` forbids baked-in noise
reduction. If idea 8 is promoted, it becomes a third named, opt-in
exception, like the two before it. The experiment answers whether it's
worth that.

**Gates.**

- 7 (≤ 30 s, cached): for pixel-local and B on the benchmark, the share of
  error energy within the carrier bands at (π, 0), (0, π) and (π, π).
  **Kill 7** if it is under 20%: there is little period left to scramble.
- 8 (≤ 2 min): fit the noise model on the samples, then compute the
  predicted noise ratio between mono and colour output at mid-grey for
  ISO 200, 1600 and 6400. **Kill 8** if it is within 15% at all three. The
  preview's noise is then already close enough.

**Metrics** (new to the harness, all cheap):

- **Carrier share**: carrier-band energy as a share of total error energy.
  This is 7's main number, and it should fall.
- **Noise-curve error**: output noise against level, compared with the
  simulated mono capture's. This is 8's main number.
- **Noise power spectrum shape** against the mono capture's (a radially
  averaged log ratio).
- PSNR against the clean spectral mono, for the signal.

**Home scenes.** Flat grey ramps at three noise levels (for 8), and red
light plus colour edges (for 7, where the grid remains).

**T1 bar.**

- 7: carrier share down at least 50%, PSNR down by less than 0.3 dB.
- 8: noise-curve error at least halved against the best baseline at every
  noise level, PSNR not below baseline at gain 400.

**Cost risk.** Low. The four phase-shifted grids cost 4× pixel-local, which
is still inside the 1 s budget for 256².

### 11. Paint-by-numbers

**Insight.** Real scenes hold a few hundred materials, not a continuum of
colours. Estimate the colour *values* globally, from thousands of clean
merge-4 blocks, and decide only the *assignment* locally. A graph cut can
put a label boundary between two photosites. Fine brightness detail inside
one material keeps its single label unless switching beats the boundary
cost, so it is not mistaken for a hue change. That turns the hybrid's
unanswerable local question (detail, or a hue edge?) into a global one:
does another palette colour explain these photosites better?

**Gate (≤ 2 min, real frames).** Cluster each GR IV sample's merge-4 block
chromaticities, excluding clipped and dark blocks.

- **Kill** if more than 20% of the blocks fall over 0.1 log-ratio from every
  palette colour at K = 256. That would mean scenes aren't palette-like
  enough.
- Record the K needed for 95% coverage.

**Build, kept inside the cost budget.**

1. **Palette**: weighted k-means in log-chromaticity on merge-4 blocks.
   Pick K by the gate's coverage rule.
2. **Coarse labels**: label each block by its smoothed chromaticity's
   nearest palette entry. This is fast and handles the large majority of
   blocks.
3. **Boundary refinement**: only where a block's 3×3 neighbourhood has
   more than one label, choose per photosite among those ≤ 3 candidates.
   Run 3 iterations of ICM on the local likelihood (the site's value
   against `L·c_label`, with L from the site's own block) plus a Potts cost.
   A full graph cut is out of budget and probably unnecessary.
4. **Gradients**: inside each label, allow a smooth correction to the
   palette colour (pixel-local's wide window, but only over sites with the
   same label). Slow gradients then don't break into bands.
5. **Mixed pixels**: on boundary sites, blend the two labels' gains by the
   likelihood ratio instead of switching hard.

**Home scenes.** Materials, colour edges and text on colour. Zone plate and
neutral detail must not drop, because that is where this idea claims to
beat the hybrid.

**T1 bar.**

- At least +0.5 dB over B on colour edges and text on colour.
- Zone plate and neutral detail no worse than colour-aware pixel-local.
- False detail admissible everywhere.

**Cost risk.** Medium: k-means on about 1.6M blocks, and the ICM on boundary
sites. Mitigations:

- fit the palette on a 10% subsample;
- the ICM touches only boundary blocks, typically under 15% of them.

## Order of work

1. **Harness first.** Build `ladder.py`, the cache, the `cfa_npy` example
   for the Rust baselines, and the new metrics (carrier share, noise curve,
   noise power spectrum).
   - Budget: one sitting. Done when T1 for colour-aware pixel-local runs in
     under 60 s with a warm cache.
2. **All five gates**, back to back. Most are under 2 minutes, and none
   needs a method built. This could end several ideas before any method
   code exists.
3. **Spectral renderer**, only if 4, 5 or 8 survives its gate.
4. **Survivors climb the ladder** in order of cost and risk: 5, 7+8, 3, 4,
   11. Each runs T0 → T1, at most one revision, then T2 in the background
   while the next idea starts.
5. **Report.** One table of verdicts, plus contact sheets for promoted
   ideas only. Append it to `experiments/moire/REPORT.md` as a new section.

**Target for the whole experiment**: about 3 hours of session time, against
about 10 for 2026-12-09's two experiments. If the harness step takes more
than an hour, stop and simplify the harness before going on.

## Calls made in this spec (check these)

- Ideas 1, 2, 6, 9, 10 and 12 from the brainstorm are out of scope.
- The tier budgets: 10 s, 60 s and 5 min, and ≤ 1 s per 256² for any method.
- At most one revision after a T1 miss, and at most 12 tuning evaluations
  per idea.
- Synthetic spectra and sensor curves rather than downloaded datasets. A
  ColorChecker shot from your GR IV would replace the Gaussian sensor
  curves with fitted ones, if you can take one.
- Idea 8 would become a third named exception to "no baked-in noise
  reduction", opt-in only.
- Colour-aware pixel-local, through the Rust example, becomes the baseline
  to beat. B and bilinear are kept for comparison.

## Left to the builder

- The exact RGB-to-reflectance lift for old scenes, as long as it is
  smooth and round-trips RGB within 1%.
- The blue-noise tile's size and how it is generated.
- The denoiser inside idea 8, as long as it is told the noise variance and
  stays inside the cost budget.
- Whether idea 3's variant (extra phases fed to self-burst) is worth trying
  after the main version, which needs no self-burst.
