# Nine new paradigms for full-size mono: quantum thinning, k-space tracks, self-bootstrapping, manifolds, low-rank algebra and transport

Dec 10, 2026 · branch `new-paradigms-v2` (branched from `claude/new-paradigms`) ·
follows [the Dec 10 five-paradigm experiment](2026-12-10-new-paradigms-mono-design.md)
and [REPORT.md](../../../experiments/moire/REPORT.md)

## Intent

The Dec 10 experiment built a fast, cached, budgeted evaluation harness
(`gates.py` + `ladder.py`, warm T1 in ~0.15 s) and gave clear verdicts on five
ideas—none promoted. Looking across every mode and experiment so far
(`merge4`, `pixel`, `pixel-local`, `pixel-edge` / B, C, D, H, S, and the five
Dec 10 paradigms), four unexamined assumptions remain shared by almost all of
them:

1. **Quantum scale is discarded on line 1.** Normalising to `[0, 1]` blinds
   every method to whether a photosite caught 3 photons or 30,000, forcing
   ad-hoc weak-channel fallbacks (`RATIO_TRUST`, `4×–8×` clamps).
2. **Colour arithmetic stays Euclidean in ratios or logs.** Near pure colour
   (`B → 0`), ratios diverge to `∞` and logs to `−∞`, blowing up noise.
3. **Demodulation starts with isotropic filters.** `pixel-local` (2×2 blocks)
   and `B` (`BINOMIAL3`) cut circular/square windows across the 2D frequency
   torus, forcing luminance and chrominance to collide at edges where they
   actually occupy parallel, disjoint tracks.
4. **One fixed hand-tuned prior is asked to fit every photo**, even though
   every 26 MP frame contains its own exact 6.5 MP `merge4` ground truth.

This spec evaluates **nine genuinely distinct paradigms** (10 gates total,
splitting #9 into `9a` and `9b`) that break those four assumptions, reusing the
existing fast harness on a clean branch `new-paradigms-v2`.

| ID | Paradigm | Where the new leverage comes from |
|---|---|---|
| `1_photon` | Quantum photon-thinning inversion | Physics: Bernoulli thinning of a Poisson photon stream + Gamma–Poisson conjugacy in real electrons |
| `2_kspace` | Steerable k-space parallel-track demodulation | Fourier geometry: non-45° edges put L and C on disjoint parallel tracks on the 2D torus, guided by Green's colour-blind quincunx |
| `3_selfboot` | Self-bootstrapped internal scale learning | Internal data: 4-phase re-mosaicing of the frame's own `merge4` RGB trains a closed-form ridge gain bank with zero external data |
| `4_fisherrao` | Fisher–Rao spherical information geometry ($S^2_+$) | Riemannian manifold: $\boldsymbol{\psi} = \sqrt{w_c v_c} = \sqrt{m}\,\mathbf{q}$ stabilises variance, removes zero singularities, and weights sites by Fisher info $q_c^2$ |
| `5_hankel` | Structured low-rank block-Hankel completion (ALOHA) | Parallel-MRI algebra: both periodic weaves/zone plates and sharp colour steps share a rank-2/3 multi-channel Hankel subspace |
| `6_isophote` | Zero-second-singular-value isophote locking | Differential geometry: $\sigma_2([\nabla R; \nabla G; \nabla B]) = 0$ permits arbitrary sharp brightness and colour edges while penalising only misaligned Bayer zippers |
| `7_mdl` | Two-part MDL / autoregressive LPC compressibility | Information theory: minimising local 2D linear-predictor entropy + gain code length penalises Bayer modulation without penalising periodic detail |
| `8_uot` | Radius-1 unbalanced optimal transport | Wasserstein geometry: separates sub-pixel edge displacement (sharp advection) from true hue change (mass source/sink) across shifted sub-lattices |
| `9a_hdr_clip` | CFA-as-HDR-bracket | Sensor asymmetry: unclipped companion channels hold 1–3 stops of real highlight detail above first-channel clip, killing the 2×2 clipped staircase |
| `9b_diffraction` | Wavelength-scaled diffraction MTF | Optics / EXIF `FNumber`: Red's Airy disk is 44% wider than Blue's at f/8+, creating real physical chromatic MTF differences |

This is a research programme in `experiments/moire/`, not a `grmono` port.

## Goals, non-goals, anti-goals

Goals:

1. **Gate all 10 premises first** (≤ 60 s per gate, ~5 min total) and review the
   gate table with the user before writing any method code.
2. **Climb only survivors** through `T0 → T1 → T2` under the existing budgets,
   producing an unambiguous verdict (`killed at gate`, `parked at T1/T2`, or
   `promoted`) for every paradigm in [REPORT.md](../../../experiments/moire/REPORT.md).
3. **Preserve `claude/new-paradigms` untouched** by developing on
   `new-paradigms-v2`.

Non-goals:

- Porting winners to Rust or changing `grmono` CLI flags (separate step after
  promotion).
- Rebuilding the existing harness (`cache.py`, `budget.py`, `rust.py`,
  `ladder.py` are reused verbatim except for the tiny hooks below).
- External training datasets or neural-network dependencies (pure NumPy / SciPy
  only).

Anti-goals (failure even if PSNR rises):

- Exceeding the false-detail admissibility bound
  `fd <= max(1.1 * fd_ref, fd_ref + 0.01)` on any judged scene.
- Regressing any sentinel (`zoneplate_colour`, `colour_edges`, `red_light`) by
  more than `0.1 dB` below the idea's reference base (`rust_pixel_local` or
  `rust_pixel_edge`).
- Exceeding **1.0 s per 256²** crop in single-threaded Python.
- Silently violating `grmono`'s pragmatic gain-only rule (gain-only where a
  photosite's channel is trustworthy; neighbour-assisted completion allowed
  only on weak/dark channels and partially clipped highlights, matching
  `pixel-edge`'s design exception). Any promoted method that uses completion
  notes the exact exception in `REPORT.md`.

## Harness delta and shared rules

The existing ladder (`experiments/moire/ladder.py`), cache
(`experiments/moire/cache/`), baselines (`bilinear`, `B_diffusion`,
`pixel_local`, `rust_pixel_local`, `rust_pixel_edge`), and verdict builder
(`verdicts.py`) remain unchanged, with three minimal additions:

1. **New gate modules** under `experiments/moire/moire/gates/` registered in
   `gates.py` alongside the existing Dec 10 gates (old gates remain runnable).
   `verdicts.py` maps any new ladder idea names cleanly to their gates.
2. **Optional `hdr_clip` invariant variant** in `moire/invariants.py` (added
   only if `9a_hdr_clip` survives its gate): `Idea.hdr_clip: bool = False`.
   When `True`, `T0` replaces `clip_rule` (which demands exact equality with
   `merge4_up` on partially clipped blocks) with `hdr_clip_rule`:
   - fully clipped blocks (all 3 channels ≥ 1.0) must output flat 1.0;
   - partially clipped neutral/coloured highlights must stay finite,
     monotonically non-decreasing with scene irradiance, and grid-free (`grid <
     0.01`) on flat partially clipped patches.
3. **Conditional new scenes** (built *only* if their respective gate survives):
   - `clipped_highlights` (for `9a_hdr_clip`): 512² scene with bright sky
     gradients (1.0–1.4× neutral clip so G clips while R/B remain linear) and
     coloured point/strip lights (R clipping 2–3 stops ahead of G/B), plus a
     boolean mask `partial_clip` for `psnr_masked:partial_clip`. `Case` adds
     `clamp: bool = True`; `clipped_highlights` sets `clamp = False` so
     `ladder.py` scores recovered highlight headroom against unclamped `truth`
     without affecting any existing clamped case.
   - `diffraction_f8` (for `9b_diffraction`): 512² neutral zone plate + sharp
     edges convolved per channel with ideal circular Airy PSFs at f/8 for
     λ = 630, 540, 460 nm on a 3.76 µm pitch (`truth` uses the polychromatic
     average Airy PSF).
4. **Pair sheets** (`run_real.sheet_pair`): written only if at least one idea
   is promoted at T2.

### Budgets and tuning discipline (identical to Dec 10)

- **Gate (`G`)**: ≤ 60 s target, hard timeout 120 s.
- **Smoke (`T0`)**: ≤ 10 s, all five invariants + ≤ 1.0 s on 256² `texture`.
- **Screen (`T1`)**: ≤ 60 s per evaluation; 128² crops, seed 0, `iso in (None,
  400)`, home scenes + 3 sentinels.
- **Tuning**: at most **2 parameters**, at most **12 evaluations** via
  `ladder.py tune` (6 home-only → top 2 full T1 → ≤ 4 edge extensions).
- **Kill rule**: at most **1 revision** after a T1 miss; a second T1 miss parks
  the idea and records its numbers.
- **Confirm (`T2`)**: ≤ 300 s in the background; 256² crops, seeds 2–4,
  `iso in (None, 4000, 400)`, all scenes + 9 real crops.

## The ten gates and nine paradigms

Each idea below specifies its exact premise gate, kill threshold, method sketch
(explicitly bounded to ≤ 1.0 s per 256²), home scenes, T1 bar, and cost risk.
Unless noted, `base = "rust_pixel_edge"` (currently the strongest balanced
full-size mode in `grmono`, matching B to 6e-7; `rust_pixel_local` and
`bilinear` are always reported alongside in T1/T2 tables).

---

### `1_photon` — Quantum photon-thinning inversion (Gamma–Poisson conjugacy)

**Insight.** A Bayer dye performs Bernoulli thinning of a Poisson photon stream
with survival probability $p_c$, destroying $N_{\text{lost}} \sim
\text{Poisson}((1 - p_c)\Lambda)$ independently of $N_{\text{obs}} \sim
\text{Poisson}(p_c \Lambda)$. Working in real electron counts (from `cfa.noise`
where electron gain $g = 1/b$ and read variance $\sigma_r^2 = a g^2$, or
estimated on real crops via `moire/noise.py`) with local irradiance prior
$\Lambda \sim \text{Gamma}(\alpha, \beta)$ gives the exact conjugate posterior:
$$\hat{N}_{\text{mono}} = N_{\text{obs}} + (1 - p_c)\frac{\alpha + N_{\text{obs}}}{\beta + p_c}$$
At high SNR / strong channels ($\beta \ll p_c$) this reduces to exact
multiplicative gain $N_{\text{obs}} / p_c$; at weak channels or deep shadows
($p_c \to 0$ or $\beta \gg p_c$) it keeps $N_{\text{obs}}$ unamplified and
completes only the destroyed photons, removing ad-hoc `RATIO_TRUST` thresholds.

**Gate (≤ 30 s, synthetic).** On `red_light` and `zoneplate_colour` (128²,
`iso in (None, 400)`), give three estimators the same oracle local chromaticity
$p_c$ and local irradiance $(\mu, \text{var})$: (i) pure multiplicative
$v/p_c$, (ii) `B`'s fixed `RATIO_TRUST = 0.2` blend, and (iii) Gamma–Poisson
posterior (with shifted-Poisson read-noise offset $\sigma_r^2$).
- **Kill** if Gamma–Poisson fails to beat *both* pure multiplicative and fixed
  `RATIO_TRUST` by ≥ **0.3 dB** on noisy `red_light` (`gain=400`), OR drops
  more than **0.05 dB** below pure multiplicative on clean `zoneplate_colour`.

**Build (if alive).**
- Obtain local chromaticity $p_c$ from `B`'s diffused carrier ratios (or
  colour-aware local gains), and local prior mean $\mu$ + structural variance
  $v_{\text{struct}} = \max(\text{Var}_{\text{local}}(L) - \text{Var}_{\text{noise}}, \epsilon)$
  from a 3×3/5×5 neighbourhood of the pilot luminance, setting
  $\alpha = \mu^2 / v_{\text{struct}}$, $\beta = \mu / v_{\text{struct}}$ in
  electron units.
- Apply the closed-form shifted-Gamma–Poisson update at every unclipped site.
- Tunable params (≤ 2): prior strength scale `prior_k` and minimum structural
  CV floor `cv_min`.

**Home scenes.** `red_light`, `colour_edges`, `zoneplate_colour`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on noisy (`gain=400`) mean across
home scenes, sentinels ≥ −0.1 dB, false detail admissible.

**Cost risk.** Very low (~0.15 s per 256²).

---

### `2_kspace` — Steerable k-space parallel-track demodulation

**Insight.** On the 2D frequency torus $[-\pi, \pi]^2$, a sharp edge at angle
$\theta$ concentrates energy on a thin 1D spoke perpendicular to $\theta$.
Luminance lies on the spoke through $(0, 0)$, while chrominance shifts onto
parallel tracks through $(\pi, \pi)$, $(\pi, 0)$, and $(0, \pi)$. For *every*
angle except exact $\pm 45^\circ$ (including horizontal $0^\circ$ and vertical
$90^\circ$), the luminance spoke and chrominance tracks are disjoint—it is
isotropic pre-filtering (`BINOMIAL3`) that smears them together. Moreover, the
Green quincunx lattice has dual lattice $\{(0, 0), (\pi, \pi)\}$—zero $(\pi, 0)$
or $(0, \pi)$ aliasing—providing a colour-blind edge-orientation compass.

**Gate (≤ 30 s, synthetic).** On clean `colour_edges` (0°, 7°, 30°, 45°) and
`text_on_colour` (256²):
1. Estimate edge angle $\hat{\theta}$ strictly from the Green quincunx lattice
   (45° diagonal differences → rotated structure tensor) and measure median
   angle error on the non-45° edge bands of `colour_edges`.
2. Measure the chrominance carrier-to-luminance-leakage energy ratio (SNR) of
   an edge-aligned oriented slit low-pass vs isotropic `BINOMIAL3` on
   `colour_edges` + `text_on_colour`.
- **Kill** if median Green-quincunx angle error > **10°** on non-45° edges OR
  oriented slit carrier SNR gain over `BINOMIAL3` is < **1.25×**.

**Build (if alive).**
- Compute local orientation $\theta(x)$ and coherence $\kappa(x) \in [0, 1]$
  from the Green quincunx structure tensor.
- Replace `B`'s isotropic `BINOMIAL3` + fixed-axis `blend_axes` with a bank of
  $K = 4$ or $8$ steerable oriented separable filters (narrow perpendicular to
  edge, wider along edge, interpolated by $\cos^2 / \sin^2$ weights of $\theta$,
  blended back to isotropic where coherence $\kappa$ is low), selecting $C_2$
  from whichever of $(\pi, 0)$ or $(0, \pi)$ sits farther from the local
  luminance spoke.
- Tunable params (≤ 2): along-edge sigma `sigma_along` and coherence gate
  `coh_k`.

**Home scenes.** `colour_edges`, `text_on_colour`, `zoneplate_colour`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on mean of `colour_edges` and
`text_on_colour`, sentinels ≥ −0.1 dB, false detail admissible.

**Cost risk.** Low (~0.25 s per 256² using a fixed bank of 4–8 separable
convolutions).

---

### `3_selfboot` — Self-bootstrapped internal scale learning

**Insight.** Every 26 MP frame yields an artifact-free 6.5 MP `merge4` RGB
image and exact `merge4` mono truth $M_{\downarrow 2}$. Re-mosaicing that RGB
in all four Bayer phases (plus the calibrated noise variance delta needed to
match full-res SNR) creates millions of exact supervised `(local Bayer patch →
true gain)` training pairs specific to *this photograph's* lighting, materials,
and textures, with zero external data.

**Gate (≤ 60 s, synthetic + real crops).**
- On 4 synthetic scenes (`bricks`, `colour_edges`, `zoneplate_colour`,
  `texture`, 256², clean + gain 400): fit a 32-bucket $5\times 5$ closed-form
  ridge-regression gain bank on the 4-phase re-mosaiced `merge4` (128²), then
  apply it at 256² and score against `B_diffusion` and `rust_pixel_local`.
- On 3 real crops (`R0000486_windows`, `R0000508_taillights`,
  `R0000523_stripes`, 384²): train on `4×` downscaled re-mosaic (96²) and test
  at `2×` (192²) against exact `merge4` ground truth.
- **Kill** if the self-trained bank fails to beat the better of `B_diffusion`
  and `rust_pixel_local` by ≥ **+0.5 dB** on at least 2 of the 4 synthetic
  scenes, OR scores below `B_diffusion` on the real-crop `4× → 2×` cross-scale
  mean.

**Build (if alive).**
- Bucket pixels by `(cfa_colour, orientation_bin, coherence_bin, sat_bin)`
  using mirror-invariant features so `phase_invariance` holds identically
  (mirroring the image mirrors the patch features and swaps horizontal angle
  bins cleanly).
- Solve closed-form Tikhonov-regularised ridge regression per bucket on the
  4-phase re-mosaiced `merge4` (matching full-res noise level when `cfa.noise`
  is non-zero), predicting each photosite's WB-normalised colour factor
  $f = u / L$ from its local $5\times 5$ WB-normalised Bayer patch.
- Guard weak channels with the same safe fallback as `B`.
- Tunable params (≤ 2): ridge regularisation `lam` and bucket count `n_buckets`
  (or patch radius).

**Home scenes.** `bricks`, `facade`, `colour_edges`, `text_on_colour`.

**T1 bar.** ≥ +0.5 dB over best baseline on mean of home scenes, sentinels ≥
−0.1 dB, false detail admissible.

**Cost risk.** Medium-low: vectorized `np.einsum` / `bincount` normal equations
for 32–64 buckets of 25 features solve in ~0.2–0.4 s per 256².

---

### `4_fisherrao` — Fisher–Rao spherical information geometry ($S^2_+$)

**Insight.** Under the variance-stabilising square-root map
$\boldsymbol{\psi} = (\sqrt{w_R R}, \sqrt{w_G G}, \sqrt{w_B B}) =
\sqrt{m}\,\mathbf{q}$ with $\mathbf{q} \in S^2_+$, mono luminance is the
squared norm $m = \|\boldsymbol{\psi}\|^2$, shot noise has uniform variance
across all channels and brightnesses, saturated zeros ($B = 0$) are smooth
finite points on the sphere equator, and each photosite's exact Fisher
information for $\sqrt{m}$ is $q_c^2$.

**Gate (≤ 30 s, synthetic).** On `red_light` and `colour_edges` (128²,
`gain=400`), initialise chromaticity from noisy `3×3` block means and smooth
with (i) Euclidean ratio diffusion (`B`'s Perona–Malik) vs (ii) tangent-space
spherical Perona–Malik on $S^2_+$ (projecting back to $\|\mathbf{q}\|_2 = 1$
each step), measuring RMS chromaticity-to-mono gain error on saturated regions
(where $\min(R, G, B) / \max(R, G, B) < 0.25$).
- **Kill** if spherical geodesic error is not at least **10% lower** than
  Euclidean ratio error on `red_light` at `gain=400`.

**Build (if alive).**
- Apply shifted square-root transform $\psi_c = \sqrt{\max(w_c v_c + d, 0)}$
  (tracking exact black shift $d$ so zero-mean dark noise stays unbiased and
  finite).
- Initialise $\mathbf{q} \in S^2_+$ from local block averages, run $T$ steps of
  geodesic Perona–Malik on $S^2_+$ using spherical arc-length gradient
  $\|\nabla_{S^2} \mathbf{q}\|$.
- Estimate $\sqrt{m}$ at each photosite by Fisher-information-weighted Bayes
  fusion of the site's own measurement $\psi_c / q_c$ (weight $q_c^2$) with the
  local neighbour estimate $\sqrt{m_{\text{loc}}}$ (weight $\tau$), then
  square back and undo the shift.
- Tunable params (≤ 2): geodesic conductance scale `kappa` and Fisher fallback
  weight `tau`.

**Home scenes.** `red_light`, `colour_edges`, `text_on_colour`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on `red_light` + `colour_edges`
mean, sentinels ≥ −0.1 dB, false detail admissible.

**Cost risk.** Low (~0.25 s per 256²).

---

### `5_hankel` — Structured low-rank block-Hankel completion (ALOHA)

**Insight.** The Bayer forward model $v_c(x) = c_k(x) L(x)$ mirrors Parallel
MRI coil-sensitivity imaging. Stacking shifted sub-patches of $(R, G_1, G_2,
B)$ into a multi-channel block-Hankel matrix puts *both* high-frequency
periodic textures (`weave`, `zoneplate_colour`) and sharp colour step edges
into a rank-2/3 subspace.

**Gate (≤ 60 s, synthetic + speed).**
1. From ground-truth RGB of `weave`, `bricks`, `colour_edges`, and
   `zoneplate_colour` (128²), build $6\times 6$ multi-channel block-Hankel
   matrices (2×2 or 3×3 Hankel shifts across 4 channels) on strided patches and
   compute median rank-3 energy fraction ($\sum_{i=1}^3 \sigma_i^2 / \sum
   \sigma_i^2$).
2. Benchmark one batched `np.linalg.svd` pass over a 256² tile at stride 4
   (4,096 small matrices).
- **Kill** if median rank-3 energy is < **95%** on `weave` OR `colour_edges`,
  OR one batched SVD pass on 256² exceeds **0.5 s**.

**Build (if alive).**
- Extract strided overlapping patches of the 4 Bayer sub-lattices (or
  initialised full-res RGB from `B`), form batched multi-channel block-Hankel
  matrices, run 2–3 iterations of singular-value hard/soft thresholding with
  data-consistency projection onto observed raw photosites.
- Aggregate overlaps, extract local channel ratios, and apply gain-only (with
  weak-channel completion fallback) to recover mono.
- Tunable params (≤ 2): target rank/threshold `tau` and iteration count
  `iters` (2–4).

**Home scenes.** `weave`, `bricks`, `zoneplate_colour`, `colour_edges`.

**T1 bar.** ≥ +1.0 dB over `rust_pixel_edge` on `weave` + `bricks` mean (or
beats `bilinear`'s 22.1 dB on `weave`), sentinels ≥ −0.1 dB, false detail
admissible.

**Cost risk.** High — gated explicitly by the 0.5 s single-pass speed check.

---

### `6_isophote` — Zero-second-singular-value isophote locking ($\sigma_2(J) = 0$)

**Insight.** For the $3\times 2$ colour Jacobian $J(x) = [\nabla R; \nabla G;
\nabla B]$, both sharp brightness edges/zone plates and razor-sharp isoluminant
colour edges have collinear gradients ($\sigma_2(J) = 0$). Only residual Bayer
aliasing and chromatic zippers inject orthogonal cross-channel gradients
($\sigma_2(J) > 0$). Minimising $\sigma_2(J)$ penalises neither brightness
contrast nor hue-edge sharpness.

**Gate (≤ 30 s, synthetic).** On clean `colour_edges`, `zoneplate_colour`,
`text_on_colour`, and `texture` (128²), reconstruct RGB from ground truth vs
from `B_diffusion` and `pixel_local` colour ratios, and compute the 95th
percentile of $\sigma_2(J) / (\sigma_1(J) + 10^{-4})$ on each.
- **Kill** if the median across the 4 scenes of the 95th-percentile ratio on
  `pixel_local`/`B` is < **2.0×** ground truth's ratio (indicating real corners
  and textures dominate $\sigma_2$ as much as Bayer error does).

**Build (if alive).**
- Initialise $(c_1, c_2)$ from `B`, form implied $(R, G, B)$ from the raw
  photosites, and run $N$ explicit gradient-descent steps minimising
  $\sum_x \sigma_2^2(J(x)) = \sum_x (\|\nabla R \times \nabla G\|^2 + \|\nabla G \times \nabla B\|^2 + \|\nabla B \times \nabla R\|^2) / (\|J\|_F^2 + \epsilon)$
  with respect to $(c_1, c_2)$ alone (exact data fidelity to raw sites is held
  by construction!).
- Tunable params (≤ 2): step size `step` and iteration count `iters`.

**Home scenes.** `colour_edges`, `text_on_colour`, `zoneplate_colour`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on `colour_edges` +
`zoneplate_colour` mean, sentinels ≥ −0.1 dB, false detail admissible.

**Cost risk.** Medium (~0.3–0.6 s for 5–10 vectorized gradient steps on 256²).

---

### `7_mdl` — Two-part MDL / autoregressive LPC compressibility

**Insight.** `docs/design.md` measured that removing the Bayer grid drops
lossless JPEG size from 71% to 65% (~3.6 MB per frame). A local 2D linear
predictor (4-tap causal Burg/LPC) predicts periodic zone plates, weaves, and
straight edges with near-zero residual while residual 2×2 Bayer modulation
explodes prediction entropy.

**Gate (≤ 30 s, synthetic).** On clean `zoneplate_colour`, `weave`,
`colour_edges`, and `texture` (128²), fit a local $16\times 16$-tile 4-tap 2D
linear predictor (solved in closed form per tile) and compute mean log-residual
variance (`0.5 * log2(var + 1e-8)` bits/pixel) for `truth`, `bilinear`,
`B_diffusion`, `pixel_local`, and `pixel`.
- **Kill** if `bilinear` achieves lower LPC bits/pixel than sharp `truth` on
  `zoneplate_colour` OR `weave` (meaning minimising LPC drives toward blur
  rather than sharp truth), OR if `pixel` adds < **15%** bits/pixel over
  `truth` on average.

**Build (if alive).**
- Tile-wise alternate between (a) closed-form 4-tap 2D LPC coefficients fitted
  on the current mono estimate, and (b) 2–3 Gauss–Newton / gradient updates on
  the smooth/edge-preserving colour ratios $(c_1, c_2)$ minimising the LPC
  prediction residual plus a sparse boundary penalty on $\nabla c$ (two-part
  MDL).
- Tunable params (≤ 2): gain-code penalty `lam_c` and LPC tile size `tile`.

**Home scenes.** `zoneplate_colour`, `weave`, `colour_edges`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on home scenes mean, sentinels ≥
−0.1 dB, false detail admissible.

**Cost risk.** Medium (~0.4–0.8 s per 256² via vectorized tile normal
equations).

---

### `8_uot` — Radius-1 unbalanced optimal transport between shifted sub-lattices

**Insight.** The four Bayer sub-lattices sit at offsets $(0, 0), (0, 1),
(1, 0), (1, 1)$. Euclidean subtraction confuses 1-pixel spatial displacement of
a sharp edge with a colour jump. Unbalanced Optimal Transport (UOT) restricted
to radius 1 separates local mass advection (keeping shifted step edges
razor-sharp via Wasserstein barycenters) from mass creation/destruction (true
hue change), with $G_1 \leftrightarrow G_2$ transport providing a colour-blind
edge-shift oracle.

**Gate (≤ 60 s, synthetic + speed).** Prototype a vectorized 5-iteration
radius-1 entropic Sinkhorn UOT alignment between $G_1$ and $G_2$ on clean
`colour_edges` and `neutral_detail` (128²), computing the midpoint Wasserstein
barycenter on edge bands (top 20% gradient pixels) vs bilinear interpolation,
plus timing 5 iterations on 256².
- **Kill** if radius-1 UOT does not beat bilinear by ≥ **+1.0 dB** on edge
  bands of `neutral_detail` / `colour_edges`, OR 5 iterations on 256² exceed
  **0.5 s**.

**Build (if alive).**
- Run vectorized radius-1 Sinkhorn UOT between $G_1$ and $G_2$ to obtain local
  sub-pixel transport plans, then align $R$ and $B$ to the common half-block
  center via UOT where the unbalanced marginal penalty absorbs pure colour
  differences without smearing edges.
- Extract edge-aligned local chromaticity ratios from the transported planes
  and apply to the raw photosites.
- Tunable params (≤ 2): entropic regularisation `eps` and unbalanced marginal
  penalty `rho`.

**Home scenes.** `colour_edges`, `text_on_colour`, `neutral_detail`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on `colour_edges` +
`text_on_colour`, sentinels ≥ −0.1 dB, false detail admissible.

**Cost risk.** High — gated explicitly by the 0.5 s timing check.

---

### `9a_hdr_clip` — CFA-as-HDR-bracket (partially clipped highlight recovery)

**Insight.** Every neighbour-based mode currently replaces any 2×2 block
containing a clipped photosite with `merge4`, causing a visible 2×2 blocky
staircase around clipped lights on all real night crops (`REPORT.md`). Yet
Green clips ~1 stop ahead of R/B on neutrals and Red clips 2–4 stops ahead of
G/B on warm/red lights—so unclipped companion channels hold real, full-res
highlight structure.

**Gate (≤ 30 s, 30 real GR IV samples).** Scan all 30 block dumps in
`experiments/moire/data/blocks/` (using per-plane `a[:4] >= 0.999` inside
blocks where `clipped` is true) and compute, across every frame that has ≥ 10
clipped blocks, the share of clipped blocks that are *partially* clipped (at
least one colour channel unclipped) vs fully clipped.
- **Kill** if the median share of partially clipped blocks across frames with
  clipping is < **25%**.

**Build (if alive).**
- Start from `rust_pixel_edge` (or `B_diffusion`) on all unclipped blocks.
- For partially clipped blocks, propagate chromaticity ratios inward from the
  unclipped halo via harmonic / edge-aware diffusion (masked only to unclipped
  sites, 8–16 steps).
- Reconstruct each clipped photosite's value from the unclipped companion
  channel(s) at that spot divided by the propagated colour ratio, yielding
  smooth, full-resolution mono recovery up to the last channel's clip point
  (fully clipped blocks still go cleanly to flat white).
- Register with `hdr_clip=True` in `invariants.py`.
- Tunable params (≤ 2): inward diffusion steps `steps` and halo weight decay
  `sigma`.

**Home scenes.** New `clipped_highlights` (`Case.clamp = False`, so recovered
highlight headroom up to ~1.5× first-channel clip is scored against unclamped
truth) + `red_light`.

**T1 bar.** ≥ +1.5 dB over `rust_pixel_edge` inside `partial_clip` mask on
`clipped_highlights` (using `psnr_masked:partial_clip`), sentinels ≥ −0.1 dB,
false detail admissible, passes `hdr_clip=True` T0 invariants.

**Cost risk.** Very low (~0.1 s overhead over `B`, touching only clipped
regions).

---

### `9b_diffraction` — Wavelength-scaled diffraction MTF (EXIF `FNumber`)

**Insight.** Airy disk diameter scales linearly with wavelength ($2.44 \lambda
N$). At f/8 on a 3.76 µm pitch, Red's Airy disk is 44% wider than Blue's
(~3.4 vs ~2.3 photosites), giving Blue roughly 2× Red's Nyquist MTF. Neutral
edges at small apertures therefore exhibit genuine radial chromatic MTF
differences that colour estimators can misread as colour fringes.

**Gate (≤ 60 s, 30 real GR IV DNGs).**
1. Read `FNumber` from EXIF across all 30 DNGs in `samples/`.
2. On frames stopped down to `FNumber >= 5.6` vs wide open (`FNumber <= 3.5`),
   select high-contrast near-neutral edges on the pre-dumped block planes
   (`|ln(R/G)|, |ln(B/G)| < 0.15` in local averages) and measure the median
   ratio of high-frequency gradient energy `RMS(∇B) / RMS(∇R)` (normalised by
   local channel mean).
- **Kill** if < **20%** of the 30 samples are at `FNumber >= 5.6` OR the median
  stopped-down neutral `B / R` sharpness ratio is < **1.10**.

**Build (if alive).**
- Carry `f_number: float | None` on `Cfa` (optional, default `None` = no-op).
- Before estimating chromaticity ratios, match the optical bandwidth of the
  sharper G and B planes to Red's diffraction MTF (by a tiny wavelength-delta
  Gaussian kernel $\sigma(\lambda, N)$ derived directly from `f_number`), so
  chromaticity estimation sees matched PSFs and never mistakes diffraction
  fringing for hue—then apply the clean gain to the unblurred raw photosites.
- Tunable params (≤ 2): diffraction blur scale `k_diff` and edge-only mask
  threshold `grad_t`.

**Home scenes.** New `diffraction_f8` + `neutral_detail`.

**T1 bar.** ≥ +0.5 dB over `rust_pixel_edge` on `diffraction_f8`, sentinels ≥
−0.1 dB, false detail admissible.

**Cost risk.** Very low (~0.05 s overhead: two tiny separable blurs).

---

## Order of work

1. **Branch & gate scaffolding.** Create `new-paradigms-v2` from
   `claude/new-paradigms`, add the 10 new gate modules under
   `experiments/moire/moire/gates/` with unit tests, and register them in
   `gates.py`.
2. **Run all 10 gates back-to-back** (~3–5 min total). Present the complete
   gate verdict table to the user; dead ideas skip implementation completely.
3. **Conditional harness hooks.** Add `hdr_clip` / `clipped_highlights` only if
   `9a_hdr_clip` survives; add `diffraction_f8` only if `9b_diffraction`
   survives.
4. **Climb survivors** in fast-to-heavy order:
   `9a_hdr_clip` → `1_photon` → `4_fisherrao` → `2_kspace` → `3_selfboot` →
   `6_isophote` → `7_mdl` → `5_hankel` → `8_uot` → `9b_diffraction`.
   Each survivor runs `T0` → `T1` tuning (≤ 12 runs) → at most 1 revision on
   miss → background `T2` on pass.
5. **Report & wrap-up.** Append a `"Nine new paradigms (Dec 10, round 2)"`
   section to `experiments/moire/REPORT.md`, verify `verdicts.py` outputs the
   full table, render pair sheets for any promoted ideas, and run the full test
   suite.

## Calls made in this spec

- Branch `new-paradigms-v2` off `claude/new-paradigms` so the Dec 10 branch
  stays untouched.
- Split #9 into `9a_hdr_clip` and `9b_diffraction` so each physical claim is
  gated independently.
- Keep `grmono`'s pragmatic gain-only rule (`pixel-edge` level: gain-only where
  trustworthy, neighbour-assisted completion allowed on weak/dark channels and
  partially clipped highlights).
- Default reference baseline is `rust_pixel_edge` (the strongest balanced
  full-size mode in `grmono`); `rust_pixel_local` and `bilinear` remain in
  every table.
- Reuse all Dec 10 budgets (≤ 60 s gates, ≤ 10 s T0, ≤ 60 s T1, ≤ 300 s T2,
  ≤ 1.0 s per 256², ≤ 2 params, ≤ 12 tuning runs, ≤ 1 revision).
