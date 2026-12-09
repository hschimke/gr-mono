# Moiré and PDE reconstruction for full-size mono — experiment design

Dec 9, 2026 · branch `claude/moire-pattern-analysis-6f2d7c`

## Intent

Find out whether moiré (frequency-domain) analysis and differential-equation
methods can beat `pixel-local` at full-size mono output. The goal is more
accurate fine detail and fewer artifacts. This is a research branch: being
experimental and weird is welcome. The yardstick is accurate detail and
high-quality output, not speed or code polish.

## Goals, non-goals, anti-goals

Goals

- Three methods, each built on the one before (the "ladder"):
  - **A. Carrier demodulation.** Model the mosaic as mono signal plus colour
    signals on carriers at (π,0), (0,π) and (π,π). Estimate the colour with
    adaptive, direction-aware filters, then subtract it.
  - **B. Diffusion-smoothed colour.** Swap the Gaussian for edge-aware
    diffusion of the colour field, steered by A's mono estimate. Alternate
    between the mono and colour estimates.
  - **C. Variational reconstruction.** Solve for the mono image and a smooth
    colour field that together explain the raw photosites, with
    total-variation regularisation, by gradient flow. B's output is the
    starting point.
- **D. De-humming the grid (wildcard, off the ladder).** Read each row of
  photosites as an audio recording, one photosite per sample. The colour
  grid is then a tone at exactly the Nyquist frequency, and its loudness
  and phase follow the local colour, like mains hum whose level wanders.
  Audio restoration removes hum with an adaptive notch filter that tracks
  it sample by sample. Here that becomes a Kalman smoother: the hidden
  state is the local carrier amplitudes (the colour), each photosite is one
  observation, and the model expects the colour to drift slowly but allows
  sudden jumps.
  - **What it fixes.** At a colour edge the prediction error spikes, the
    filter widens its uncertainty and re-locks within one or two
    photosites. A Gaussian window smears colour across about 8 photosites.
    That is aimed straight at pixel-local's worst case: the faint grid
    around coloured lights and edges.
  - **How it runs.** Forward and backward passes (a Rauch–Tung–Striebel
    smoother), along rows and along columns. The estimates are fused
    weighted by their variances, so the 2D picture comes from four 1D
    "audio tracks".
  - **The bonus.** The per-site variance is a free confidence map. It shows
    where colour and detail can't be told apart, which is real moiré.
    There the output can fall back to merge 4 rather than guess.

  D is scored on the same benchmark as the ladder, and its colour estimate
  can also replace A's as B's input if it wins.
- A **synthetic ground-truth benchmark**: known high-resolution scenes,
  mosaiced, with each method scored against the true mono image.
- An honest write-up: what won, by how much, and where each method fails.

Non-goals

- Production code, CLI flags or DNG output changes. Anything that wins gets
  ported to Rust later, as a separate piece of work.
- Speed.

Anti-goals

- **Invented detail.** Crisp-looking but wrong texture or text is worse than
  blur. The ground-truth benchmark exists to catch it.
- Claiming a win from the grid metric alone, which measures cleanliness and
  not accuracy.
- Touching the existing modes or their tests.

**Constraint lifted on this branch:** the design's anti-goal "neighbours
never set a pixel's value or detail" does not apply here (user decision,
Dec 9).

## Approaches

| Approach | Trade-off |
|---|---|
| A only | Fast and principled. Fails where luminance detail overlaps the carriers. |
| B only | Targets pixel-local's known weak spots. Still limited by the colour estimate it starts from. |
| C only | Highest ceiling. Slow, and risks invented detail. |
| **Full ladder A→B→C (picked)** | Every rung is measured, so we learn what each idea adds. |

## How (my calls)

- A small Rust example dumps each sample's CFA data (normalised photosites,
  pattern, white-balance neutral, clip mask) to `.npy`, so decoding stays
  exact.
- Prototypes live in Python (numpy/scipy) in `experiments/moire/` on this
  branch, run from a scratch virtual environment.
- Baselines: merge 4 (upsampled), pixel, pixel-local (re-implemented and
  checked against the Rust output), and a bilinear demosaic as a reference.
- Benchmark scenes: colour zone plate, fine text on coloured backgrounds,
  coloured edges at several angles, a small saturated light with glow, and
  natural texture. The truth is the weighted mono `wR·R + wG·G + wB·B` at
  full resolution, with photon noise added at a couple of ISO levels.
- Metrics: PSNR on the truth, error by frequency band (how much true detail
  survives), the existing grid metric, and a false-detail score (energy the
  output has that the truth lacks).
- Real files: R0000486, R0000508 (night, number plate) and R0000523, with
  100% crops side by side.

## Left to the builder

The filter designs, diffusion schedules, regularisation weights and solver
details: that is the experiment.
