//! The conversion maths: CFA photosites to linear grey values.
//!
//! Every output value is a weighted sum of photosites from its own pixel or
//! its own CFA-aligned 2×2 block, nothing else. In both modes 1.0 is the
//! point where a neutral grey's first channel clips, and output is clamped
//! there. Values below 0 (noise under the black level) are kept.

use crate::{Cells, CfaImage, Color, Weights};

/// A linear greyscale image: 0 is black, 1 is white, below 0 is noise
/// under the black level.
#[derive(Clone, Debug, PartialEq)]
pub struct MonoImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl MonoImage {
    pub fn at(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.width + col]
    }
}

/// Runs `f(row_index, row)` over every output row, on threads when the
/// `parallel` feature is on.
fn for_each_row<T: Send>(data: &mut [T], width: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        data.par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| f(y, row));
    }
    #[cfg(not(feature = "parallel"))]
    data.chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| f(y, row));
}

/// A 2×2 pattern's per-position values as `[row][col]`.
fn bayer2<T: Copy>(v: &[T]) -> [[T; 2]; 2] {
    [[v[0], v[1]], [v[2], v[3]]]
}

/// Merge 4: one grey pixel per 2×2 block.
///
/// The two greens are averaged so each colour counts once:
/// `m = (w_R·r + w_G·(g1+g2)/2 + w_B·b) / (w_R + w_G + w_B)`. No white
/// balance gains are applied, so the light's colour shifts tones as it
/// would on a bare mono sensor. AsShotNeutral only sets the white point:
/// the value of `m` on a neutral grey when its first channel clips.
///
/// The output is half the input in each dimension, rounded down.
///
/// Bayer only: it panics on any other pattern.
pub fn merge4(cfa: &CfaImage, weights: Weights) -> MonoImage {
    assert!(cfa.pattern.is_bayer(), "merge4 needs a 2×2 Bayer pattern");
    let (width, height) = (cfa.width / 2, cfa.height / 2);
    let share = merge4_shares(cfa, weights);
    let scales = bayer2(&cfa.scales());
    let mut coef = [[0f32; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            coef[r][c] = share[r][c] * scales[r][c];
        }
    }
    let black = bayer2(&cfa.black);

    let mut data = vec![0f32; width * height];
    for_each_row(&mut data, width, |y, out| {
        let top = &cfa.samples[(2 * y) * cfa.width..][..cfa.width];
        let bottom = &cfa.samples[(2 * y + 1) * cfa.width..][..cfa.width];
        for (x, o) in out.iter_mut().enumerate() {
            let (c0, c1) = (2 * x, 2 * x + 1);
            let m = coef[0][0] * (top[c0] as f32 - black[0][0])
                + coef[0][1] * (top[c1] as f32 - black[0][1])
                + coef[1][0] * (bottom[c0] as f32 - black[1][0])
                + coef[1][1] * (bottom[c1] as f32 - black[1][1]);
            *o = m.min(1.0);
        }
    });
    MonoImage {
        width,
        height,
        data,
    }
}

/// Merge 4's factor for each 2×2 position, applied to normalised values:
/// weight, green averaging and white point folded together.
fn merge4_shares(cfa: &CfaImage, weights: Weights) -> [[f32; 2]; 2] {
    let sum = weights.r + weights.g + weights.b;
    let n = cfa.neutral_unit();
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / sum;
    bayer2(&cfa.pattern.colors).map(|row| {
        row.map(|color| {
            let share = match color {
                crate::Color::Green => weights.g / 2.0,
                _ => weights.of(color),
            };
            share / (sum * m_white)
        })
    })
}

/// Pixel by pixel: one grey pixel per photosite.
///
/// Each photosite is scaled by its channel's white-balance gain
/// `g_c = max(n) / n_c`, so a neutral grey reads the same on every site, and
/// by its filter weight: `p = min(1, w_c·g_c·v)`. Clamping at 1 makes blown
/// neutrals flat white on every site, so pulling highlights down shows no
/// checkerboard.
pub fn pixel(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let n = cfa.neutral;
    let max = n.iter().copied().fold(f32::MIN, f32::max);
    let (rows, cols) = (cfa.pattern.rows, cfa.pattern.cols);
    let mut coef = vec![0f32; rows * cols];
    let mut range = vec![0f32; rows * cols];
    for (i, &color) in cfa.pattern.colors.iter().enumerate() {
        coef[i] = weights.of(color) * (max / n[color.index()]);
        range[i] = cfa.white - cfa.black[i];
    }
    let black = &cfa.black;
    let width = cfa.width;

    let mut data = vec![0f32; width * cfa.height];
    for_each_row(&mut data, width, |y, out| {
        let src = &cfa.samples[y * width..][..width];
        let at = (y % rows) * cols;
        let (k, b, d) = (
            &coef[at..at + cols],
            &black[at..at + cols],
            &range[at..at + cols],
        );
        for (x, (o, &s)) in out.iter_mut().zip(src).enumerate() {
            let p = x % cols;
            // Divide rather than multiply by a reciprocal, so a site exactly
            // at white gives exactly 1 and blown areas are perfectly flat.
            *o = (k[p] * ((s as f32 - b[p]) / d[p])).min(1.0);
        }
    });
    MonoImage {
        width,
        height: cfa.height,
        data,
    }
}

/// How far, in photosites, the local gains in [`pixel_local`] reach: the
/// Gaussian sigma of their smoothing, applied on the cell grid as this
/// divided by the cell size. Smaller follows colour edges more closely but
/// takes more detail out of the photosites; larger leaves some grid along
/// colour edges. 4 photosites (2 Bayer blocks) worked best on real GR IV
/// files.
pub const LOCAL_GAIN_REACH: f32 = 4.0;

/// Keeps the local gains steady where a position saw almost no light: near
/// this much smoothed signal (on the 0..1 scale) they fade to the camera's
/// white-balance gains.
const LOCAL_GAIN_FLOOR: f32 = 1.0 / 4096.0;

/// How alike a neighbour's colour must be to this block's for it to lend
/// its gains: the Gaussian sigma of the difference in log colour ratios,
/// roughly a 30% difference in a channel's share of the light. Tighter
/// follows colour edges more closely, but noise and fine detail then read as
/// colour, and photosite detail is lost.
const COLOUR_SIGMA: f32 = 0.3;

/// Neighbours are compared by their colour smoothed over this many
/// photosites (divided by the cell size on the cell grid), so their own
/// fine detail and noise don't count as colour.
const COLOUR_GUIDE_REACH: f32 = 3.0;

/// Added to signal before taking colour ratios (on the 0..1 scale), so the
/// colour of near-black blocks, which is mostly noise, reads as neutral.
const COLOUR_FLOOR: f32 = 0.002;

/// A photosite whose local gain is this many times its white-balance gain
/// starts fading towards its block's merge 4 value, and has fully faded at
/// [`GAIN_FADE_END`]. Such a site saw almost none of the light around it
/// (blue next to a red lamp): its value is mostly noise, and a gain of 20 or
/// more turns that noise into black and white dots.
const GAIN_FADE_START: f32 = 4.0;
const GAIN_FADE_END: f32 = 8.0;

/// Pixel by pixel with local gains: one grey pixel per photosite, with no
/// filter grid.
///
/// Neighbours set each photosite's gain, never its value or detail. On the
/// 2×2 block grid:
///
/// 1. Merge 4 before its clamp (`m`), and each position's photosites
///    (`v_p`). Blocks with a clipped photosite are left out of everything
///    below, so blown highlights don't pull on their surroundings.
/// 2. Each block's colour: `ln((v_p + f) / (m + f))` for the four
///    positions, with a small floor `f` ([`COLOUR_FLOOR`]). Each block is
///    compared by its own colour; neighbours by theirs smoothed
///    ([`COLOUR_GUIDE_REACH`]). Smoothing equally, not weighted by
///    brightness, keeps a bright area from setting the colour of the dark
///    blocks next to it.
/// 3. Each position's gain, `k_p = Σw·m / Σw·v_p`, over a Gaussian
///    neighbourhood ([`LOCAL_GAIN_REACH`]) in which each neighbour's weight
///    also falls with how different its colour is ([`COLOUR_SIGMA`]). Gains
///    are borrowed only from blocks of similar colour, so a dark block next
///    to a bright one of another colour isn't given the bright side's
///    gains, which left a dotted fringe along colour edges. The block itself
///    is left out of its own sums: its gain comes only from its neighbours,
///    so its photosites' detail can't normalise itself away. (Only if every
///    neighbour is clipped or outside the frame does it use its own.) Where
///    the sum of `v_p` is near zero ([`LOCAL_GAIN_FLOOR`]) the gain fades to
///    `g_p`, the camera's white-balance gain, rather than dividing noise by
///    noise.
///
/// Every photosite then becomes `p = min(1, k_p·v)`. Two cases use the
/// block's own merge 4 value instead, which comes from its four photosites
/// and nothing else. A block with a clipped photosite has lost its colour,
/// so all four of its sites take it. A site whose gain is far above its
/// white-balance gain ([`GAIN_FADE_START`]) saw almost none of the light, so
/// it fades towards it.
///
/// In an area of even colour every site reads merge 4's value, so the grid
/// is gone and tones match merge 4, filter weights included. This is the
/// one mode that uses neighbouring photosites: it assumes colour changes
/// more slowly than brightness, as demosaicing does.
pub fn pixel_local(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let cells = cfa.cells();
    match cells.slots {
        4 => pixel_local_cells::<4>(cfa, weights, cells),
        _ => pixel_local_cells::<3>(cfa, weights, cells),
    }
}

/// Merge 4's factor for each colour on a cell, applied to normalised
/// values: weight, averaging over the cell's `count` sites of that colour,
/// and white point folded together. For a Bayer block these are exactly
/// [`merge4_shares`]'s.
fn cell_shares(cfa: &CfaImage, weights: Weights, count: [usize; 3]) -> [f32; 3] {
    let sum = weights.r + weights.g + weights.b;
    let n = cfa.neutral_unit();
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / sum;
    let w = [weights.r, weights.g, weights.b];
    [0, 1, 2].map(|c| (w[c] / count[c] as f32) / (sum * m_white))
}

/// [`pixel_local`] on a grid of cells with `S` gain slots each: 4 for Bayer
/// blocks (one per position), 3 for X-Trans cells (one per colour).
fn pixel_local_cells<const S: usize>(cfa: &CfaImage, weights: Weights, cells: Cells) -> MonoImage {
    let size = cells.size;
    let [oy, ox] = cells.origin;
    let (bw, bh) = (
        cfa.width.saturating_sub(ox) / size,
        cfa.height.saturating_sub(oy) / size,
    );
    if bw == 0 || bh == 0 {
        // Smaller than one cell: nothing to take gains from.
        return pixel(cfa, weights);
    }
    let blocks = bw * bh;

    // Each colour's count in a cell, which is the same for every cell.
    let mut count = [0usize; 3];
    for i in 0..size {
        for j in 0..size {
            count[cfa.color_at(oy + i, ox + j).index()] += 1;
        }
    }
    let colour_share = cell_shares(cfa, weights, count);
    let scales = cfa.scales();
    // How many photosites feed each slot.
    let mut per_slot = [0usize; S];
    for i in 0..size {
        for j in 0..size {
            per_slot[cfa.slot_at(oy + i, ox + j)] += 1;
        }
    }

    // Pass 1: on the cell grid, each slot's normalised value (the mean of
    // its photosites), merge 4 before its clamp at white, and which cells
    // have no clipped photosite.
    let mut v: [Vec<f32>; S] = std::array::from_fn(|_| vec![0f32; blocks]);
    let mut m = vec![0f32; blocks];
    let mut ok = vec![true; blocks];
    for y in 0..bh {
        for x in 0..bw {
            let i = y * bw + x;
            let mut seen = [0usize; S];
            for di in 0..size {
                for dj in 0..size {
                    let (r, c) = (oy + size * y + di, ox + size * x + dj);
                    let s = cfa.samples[r * cfa.width + c] as f32;
                    if s >= cfa.white {
                        ok[i] = false;
                    }
                    let pos = cfa.pattern.index(r, c);
                    let val = (s - cfa.black[pos]) * scales[pos];
                    let slot = cfa.slot_at(r, c);
                    v[slot][i] = if seen[slot] == 0 {
                        val
                    } else {
                        v[slot][i] + val
                    };
                    seen[slot] += 1;
                    m[i] += colour_share[cfa.pattern.colors[pos].index()] * val;
                }
            }
            for (slot, vs) in v.iter_mut().enumerate() {
                if per_slot[slot] > 1 {
                    vs[i] /= per_slot[slot] as f32;
                }
            }
        }
    }
    // Clipped cells count as zero signal with zero weight.
    let mask = |a: &[f32]| -> Vec<f32> {
        a.iter()
            .zip(&ok)
            .map(|(&a, &ok)| if ok { a } else { 0.0 })
            .collect()
    };
    let m_ok = mask(&m);
    let v_ok: [Vec<f32>; S] = std::array::from_fn(|p| mask(&v[p]));

    // Each cell's own colour, as log ratios to merge 4, and the same
    // smoothed over unclipped cells: what neighbours are compared by.
    let f = COLOUR_FLOOR;
    let own: [Vec<f32>; S] = std::array::from_fn(|p| {
        (0..blocks)
            .map(|i| ((v[p][i].max(0.0) + f) / (m[i].max(0.0) + f)).ln())
            .collect()
    });
    let guide_sigma = COLOUR_GUIDE_REACH / size as f32;
    let colour: Vec<[f32; S]> = {
        let weight = blur(&mask(&vec![1.0; blocks]), bw, bh, guide_sigma);
        let smooth: [Vec<f32>; S] =
            std::array::from_fn(|p| blur(&mask(&own[p]), bw, bh, guide_sigma));
        (0..blocks)
            .map(|i| {
                let w = weight[i];
                std::array::from_fn(|p| if w > 0.0 { smooth[p][i] / w } else { 0.0 })
            })
            .collect()
    };

    // Pass 2: gains, from neighbours of similar colour.
    let max = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let wb: [f32; S] = std::array::from_fn(|p| {
        let color = if S == 4 {
            cfa.color_at(p / 2, p % 2)
        } else {
            [Color::Red, Color::Green, Color::Blue][p]
        };
        max / cfa.neutral[color.index()]
    });
    let sigma = LOCAL_GAIN_REACH / size as f32;
    let reach = (3.0 * sigma).ceil() as isize;
    let taps: Vec<(isize, isize, f32)> = (-reach..=reach)
        .flat_map(|dy| (-reach..=reach).map(move |dx| (dy, dx)))
        .map(|(dy, dx)| {
            let d2 = (dy * dy + dx * dx) as f32;
            (dy, dx, (-d2 / (2.0 * sigma * sigma)).exp())
        })
        // Leave out the cell itself: neighbours set its gain.
        .filter(|&(dy, dx, w)| w >= 1e-3 && (dy, dx) != (0, 0))
        .collect();
    let colour_k = 1.0 / (2.0 * COLOUR_SIGMA * COLOUR_SIGMA);
    // Per cell and slot: the gain, and how far to fade to merge 4.
    let mut gains = vec![([0f32; S], [0f32; S]); blocks];
    for_each_row(&mut gains, bw, |y, row| {
        for (x, (k, fade)) in row.iter_mut().enumerate() {
            let i = y * bw + x;
            let here: [f32; S] = std::array::from_fn(|p| own[p][i]);
            let (mut sum_w, mut sum_m, mut sum_v) = (0f32, 0f32, [0f32; S]);
            for &(dy, dx, spatial) in &taps {
                let (yy, xx) = (y as isize + dy, x as isize + dx);
                if yy < 0 || xx < 0 || yy >= bh as isize || xx >= bw as isize {
                    continue;
                }
                let j = yy as usize * bw + xx as usize;
                if !ok[j] {
                    continue;
                }
                let there = colour[j];
                let d2: f32 = (0..S).map(|p| (there[p] - here[p]).powi(2)).sum();
                let w = spatial * (-d2 * colour_k).exp();
                sum_w += w;
                sum_m += w * m_ok[j];
                for (s, a) in sum_v.iter_mut().zip(&v_ok) {
                    *s += w * a[j];
                }
            }
            if sum_w <= 0.0 {
                // No usable neighbour: the cell's own colour, if it has one.
                sum_m = m_ok[i];
                sum_v = std::array::from_fn(|p| v_ok[p][i]);
                sum_w = 1.0;
            }
            for p in 0..S {
                let (d, num) = (sum_v[p] / sum_w, sum_m / sum_w);
                k[p] = ratio_gain(d, num, wb[p]);
                fade[p] = weak_fade(d, num, wb[p]);
            }
        }
    });

    // Pass 3: every photosite times its own gain. Sites outside the whole
    // cells (before the origin, or past the last whole cell) borrow the
    // nearest cell's gain. A cell with a clipped photosite has lost its
    // colour, so no gain can be trusted there: all its sites take merge 4's
    // value instead, and a site with a gain far above its white-balance
    // gain fades towards it.
    let width = cfa.width;
    let mut data = vec![0f32; width * cfa.height];
    for_each_row(&mut data, width, |r, out| {
        let by = (r.saturating_sub(oy) / size).min(bh - 1);
        for (c, o) in out.iter_mut().enumerate() {
            let bx = (c.saturating_sub(ox) / size).min(bw - 1);
            let i = by * bw + bx;
            if !ok[i] {
                *o = m[i].min(1.0);
                continue;
            }
            let p = cfa.slot_at(r, c);
            let (k, fade) = (gains[i].0[p], gains[i].1[p]);
            let b = cfa.black_at(r, c);
            // Divide, as pixel mode does, so a site at white gives exactly 1.
            let val = (cfa.samples[r * width + c] as f32 - b) / (cfa.white - b);
            let own = (k * val).min(1.0);
            *o = if fade > 0.0 {
                own + fade * (m[i].min(1.0) - own)
            } else {
                own
            };
        }
    });
    MonoImage {
        width,
        height: cfa.height,
        data,
    }
}

/// Block-level merge 4 values, clip flags, and per-photosite `ok` mask (1.0 on
/// unclipped blocks, 0.0 on blocks containing any clipped photosite).
fn bayer_clip_context(cfa: &CfaImage, weights: Weights) -> (Vec<f32>, Vec<bool>, Vec<f32>) {
    let (bw, bh) = (cfa.width / 2, cfa.height / 2);
    let share = merge4_shares(cfa, weights);
    let mut m = vec![0f32; bw * bh];
    let mut clipped = vec![false; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let i = y * bw + x;
            for (r, shares) in share.iter().enumerate() {
                for (c, &sh) in shares.iter().enumerate() {
                    let (row, col) = (2 * y + r, 2 * x + c);
                    clipped[i] |= cfa.samples[row * cfa.width + col] as f32 >= cfa.white;
                    m[i] += sh * cfa.normalised(row, col);
                }
            }
        }
    }
    let width = cfa.width;
    let block = |r: usize, c: usize| (r / 2).min(bh - 1) * bw + (c / 2).min(bw - 1);
    let ok: Vec<f32> = (0..width * cfa.height)
        .map(|i| {
            if clipped[block(i / width, i % width)] {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    (m, clipped, ok)
}

fn finish_with_clip_rule(cfa: &CfaImage, mono: &[f32], m: &[f32], clipped: &[bool]) -> MonoImage {
    let (bw, bh) = (cfa.width / 2, cfa.height / 2);
    let width = cfa.width;
    let block = |r: usize, c: usize| (r / 2).min(bh - 1) * bw + (c / 2).min(bw - 1);
    let data = (0..width * cfa.height)
        .map(|i| {
            let b = block(i / width, i % width);
            if clipped[b] {
                m[b].min(1.0)
            } else {
                mono[i].min(1.0)
            }
        })
        .collect();
    MonoImage {
        width,
        height: cfa.height,
        data,
    }
}

/// Pixel with edge-aware colour: one grey pixel per photosite, with no
/// filter grid, whose colour follows hue edges closely.
///
/// Experimental. The colour at each site is estimated from its neighbours by
/// edge-aware diffusion of colour ratios (see [`crate::edge`] for the
/// maths), and each site's own value is divided by it, as pixel-local divides
/// by its smooth gains. Unlike pixel-local the colour field is sharp at hue
/// edges, so coloured detail and colour boundaries don't leave a grid. Where a
/// site's channel is weak for the local colour (a blue site under a red
/// light) its own value can't be trusted, and its value is built from the
/// neighbourhood instead: the one place any mode lets neighbours set a value.
/// Blocks with a clipped photosite take merge 4's value, as in pixel-local.
pub fn pixel_edge(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (m, clipped, ok) = bayer_clip_context(cfa, weights);
    let mono = crate::edge::edge_mono(cfa, weights, &ok);
    finish_with_clip_rule(cfa, &mono, &m, &clipped)
}

/// Experimental. Pixel with 2D linear-predictive MDL refinement: starts from
/// [`pixel_edge`] and refines the colour carriers to minimise a tile-wise
/// symmetric 2D linear-prediction residual plus ratio Huber TV (see
/// [`crate::mdl`]). Cuts grid energy around fine weaves, colour edges and
/// bright night lights while keeping constant-hue gradients unbiased.
pub fn pixel_mdl(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (m, clipped, ok) = bayer_clip_context(cfa, weights);
    let mono = crate::mdl::mdl_mono(cfa, weights, &ok);
    finish_with_clip_rule(cfa, &mono, &m, &clipped)
}

/// Experimental. Pixel with quantum photon-thinning inversion: starts from
/// [`pixel_edge`], estimates the frame's Poisson–Gaussian noise model in real
/// electron counts, and completes absorbed dye photons via the Gamma–Poisson
/// posterior (see [`crate::photon`]). Clean frames match [`pixel_edge`]; noisy
/// shadows and saturated lights gain cleaner tones with far less false detail.
pub fn pixel_photon(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (m, clipped, ok) = bayer_clip_context(cfa, weights);
    let mono = crate::photon::photon_mono(cfa, weights, &ok);
    finish_with_clip_rule(cfa, &mono, &m, &clipped)
}

/// Experimental. Pixel with partially clipped highlight recovery: identical to
/// [`pixel_edge`] on unclipped blocks, but where a clipped 2×2 block still has
/// at least one unclipped colour channel, chromaticity is diffused inward from
/// the unclipped halo and companion channel(s) reconstruct the highlight
/// smoothly without a 2×2 merge-4 staircase (see [`crate::hdr`]).
pub fn pixel_hdr(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (m, clipped, ok) = bayer_clip_context(cfa, weights);
    let (bw, bh) = (cfa.width / 2, cfa.height / 2);
    let width = cfa.width;
    let block = |r: usize, c: usize| (r / 2).min(bh - 1) * bw + (c / 2).min(bw - 1);
    let merge4_up: Vec<f32> = (0..width * cfa.height)
        .map(|i| m[block(i / width, i % width)])
        .collect();
    let _ = clipped;
    let mono = crate::hdr::hdr_mono(cfa, weights, &ok, &merge4_up);
    MonoImage {
        width,
        height: cfa.height,
        data: mono.into_iter().map(|v| v.min(1.0)).collect(),
    }
}

/// How far a position should fade towards merge 4 because it saw almost
/// none of the light: 0 up to a gain of [`GAIN_FADE_START`] times its
/// white-balance gain `wb`, 1 from [`GAIN_FADE_END`]. The gain is judged with
/// a floor on both sums, so where everything is near black it reads as `wb`
/// and nothing fades, but a channel that saw nothing next to bright light
/// reads as a huge gain.
fn weak_fade(d: f32, num: f32, wb: f32) -> f32 {
    let eps = LOCAL_GAIN_FLOOR;
    let gain = (num.max(0.0) + eps * wb) / (d.max(0.0) + eps);
    ((gain / wb - GAIN_FADE_START) / (GAIN_FADE_END - GAIN_FADE_START)).clamp(0.0, 1.0)
}

/// A position's gain from smoothed sums: merge 4 (`num`) over the
/// position's own signal (`d`), fading to the white-balance gain `wb` where
/// the position saw almost nothing.
fn ratio_gain(d: f32, num: f32, wb: f32) -> f32 {
    if d <= 0.0 {
        return wb;
    }
    let eps = LOCAL_GAIN_FLOOR;
    let trust = d * d / (d * d + eps * eps);
    trust * (num.max(0.0) / d) + (1.0 - trust) * wb
}

/// Separable Gaussian blur of a `w`×`h` plane. Near the edges the kernel is
/// renormalised over the part inside the image, so edges aren't darkened.
fn blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as usize;
    let kernel: Vec<f32> = (0..=radius)
        .map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp())
        .collect();
    let pass = |src: &[f32], len: usize, count: usize, stride: usize, step: usize| {
        let mut out = vec![0f32; src.len()];
        for line in 0..count {
            let base = line * stride;
            for i in 0..len {
                let (mut acc, mut norm) = (0f32, 0f32);
                let lo = i.saturating_sub(radius);
                let hi = (i + radius).min(len - 1);
                for j in lo..=hi {
                    let k = kernel[i.abs_diff(j)];
                    acc += k * src[base + j * step];
                    norm += k;
                }
                out[base + i * step] = acc / norm;
            }
        }
        out
    };
    let rows = pass(src, w, h, w, 1);
    pass(&rows, h, w, 1, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfa::CfaPattern;
    use crate::Color::{self, *};

    const W: f32 = 16383.0;
    const RGGB: [[Color; 2]; 2] = [[Red, Green], [Green, Blue]];

    /// A mosaic where each photosite reads `level(color) * neutral_c` of the
    /// range above black: `level = 1` is a neutral at its first clip.
    fn mosaic(
        w: usize,
        h: usize,
        pattern: [[Color; 2]; 2],
        black: [[f32; 2]; 2],
        neutral: [f32; 3],
        level: impl Fn(usize, usize, Color) -> f32,
    ) -> CfaImage {
        let max = neutral.iter().copied().fold(0.0, f32::max);
        let mut samples = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                let color = pattern[r % 2][c % 2];
                let b = black[r % 2][c % 2];
                let v = level(r, c, color) * neutral[color.index()] / max;
                samples.push((b + v * (W - b)).round().clamp(0.0, W) as u16);
            }
        }
        let cfa = CfaImage {
            width: w,
            height: h,
            samples,
            pattern: CfaPattern::bayer(pattern),
            black: black.concat(),
            white: W,
            neutral,
        };
        cfa.validate().unwrap();
        cfa
    }

    const BLACK: [[f32; 2]; 2] = [[512.0, 514.0], [510.0, 512.0]];
    const DAYLIGHT: [f32; 3] = [0.45, 1.0, 0.62];

    fn assert_flat(img: &MonoImage, expected: f32, tol: f32) {
        for (i, v) in img.data.iter().enumerate() {
            assert!((v - expected).abs() <= tol, "pixel {i}: {v} != {expected}");
        }
    }

    #[test]
    fn flat_grey_is_flat_in_both_modes() {
        for pattern in [
            RGGB,
            [[Green, Red], [Blue, Green]],
            [[Blue, Green], [Green, Red]],
            [[Green, Blue], [Red, Green]],
        ] {
            let cfa = mosaic(8, 6, pattern, BLACK, DAYLIGHT, |_, _, _| 0.18);
            assert_flat(&merge4(&cfa, Weights::NONE), 0.18, 2e-4);
            assert_flat(&pixel(&cfa, Weights::NONE), 0.18, 2e-4);
        }
    }

    #[test]
    fn neutral_at_first_clip_is_exactly_white_in_merge4() {
        let cfa = mosaic(4, 4, RGGB, [[0.0; 2]; 2], DAYLIGHT, |_, _, _| 1.0);
        // Green is the first channel to clip and sits exactly at white.
        assert!(cfa.samples.contains(&(W as u16)));
        assert_flat(&merge4(&cfa, Weights::NONE), 1.0, 1e-4);
        assert_flat(&merge4(&cfa, Weights::RED), 1.0, 1e-4);
    }

    #[test]
    fn blown_neutral_highlights_are_uniform_white_in_pixel_mode() {
        // Two stops past first clip: green is pinned at white, red and blue
        // still have headroom.
        let cfa = mosaic(6, 6, RGGB, BLACK, DAYLIGHT, |_, _, _| 4.0);
        let out = pixel(&cfa, Weights::NONE);
        assert_flat(&out, 1.0, 0.0);
    }

    #[test]
    fn merge4_clamps_at_white() {
        let cfa = mosaic(4, 4, RGGB, BLACK, DAYLIGHT, |_, _, _| 4.0);
        assert_flat(&merge4(&cfa, Weights::NONE), 1.0, 0.0);
    }

    #[test]
    fn below_black_noise_survives() {
        let mut cfa = mosaic(4, 4, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.0);
        cfa.samples.iter_mut().for_each(|s| *s -= 20);
        assert!(merge4(&cfa, Weights::NONE).data.iter().all(|&v| v < 0.0));
        assert!(pixel(&cfa, Weights::NONE).data.iter().all(|&v| v < 0.0));
    }

    #[test]
    fn greens_use_their_own_black_levels() {
        // Same normalised signal, very different black per green site.
        let black = [[500.0, 600.0], [400.0, 500.0]];
        let cfa = mosaic(4, 4, RGGB, black, [1.0, 1.0, 1.0], |_, _, _| 0.5);
        assert_flat(&pixel(&cfa, Weights::NONE), 0.5, 1e-4);
        assert_flat(&merge4(&cfa, Weights::NONE), 0.5, 1e-4);
    }

    #[test]
    fn merge4_is_half_size_rounded_down() {
        let cfa = mosaic(7, 5, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.3);
        let out = merge4(&cfa, Weights::NONE);
        assert_eq!((out.width, out.height), (3, 2));
        assert_flat(&out, 0.3, 2e-4);
    }

    #[test]
    fn merge4_ignores_white_balance_but_pixel_mode_applies_it() {
        // Light that is pure red in raw terms: only red sites see anything.
        let cfa = mosaic(4, 4, RGGB, [[0.0; 2]; 2], [0.5, 1.0, 0.5], |_, _, c| {
            if c == Red {
                0.5
            } else {
                0.0
            }
        });
        // Red raw value is 0.5 * 0.5 = 0.25 of range.
        let m = merge4(&cfa, Weights::NONE);
        // m = 0.25/3, m_white = (0.5 + 1 + 0.5)/3.
        assert_flat(&m, 0.25 / 2.0, 1e-4);
        let p = pixel(&cfa, Weights::NONE);
        // Red gain is 2, so red sites read 0.5; the others read 0.
        assert!((p.at(0, 0) - 0.5).abs() < 1e-4);
        assert_eq!(p.at(0, 1), 0.0);
        assert_eq!(p.at(1, 1), 0.0);
    }

    #[test]
    fn no_interpolation_between_blocks_or_pixels() {
        let base = mosaic(8, 8, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.2);
        let mut poked = base.clone();
        // Brighten one photosite, the blue at (3, 5).
        poked.samples[3 * 8 + 5] += 2000;

        let (a, b) = (pixel(&base, Weights::NONE), pixel(&poked, Weights::NONE));
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(a.at(r, c) != b.at(r, c), (r, c) == (3, 5));
            }
        }
        let (a, b) = (merge4(&base, Weights::NONE), merge4(&poked, Weights::NONE));
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(a.at(r, c) != b.at(r, c), (r, c) == (1, 2));
            }
        }
    }

    #[test]
    fn red_filter_darkens_blue_and_keeps_red() {
        // Left half: saturated red object. Right half: saturated blue.
        let cfa = mosaic(8, 4, RGGB, BLACK, [1.0, 1.0, 1.0], |_, c, color| {
            match (c < 4, color) {
                (true, Red) | (false, Blue) => 0.6,
                _ => 0.05,
            }
        });
        let none = merge4(&cfa, Weights::NONE);
        let red = merge4(&cfa, Weights::RED);
        // Without a filter the two objects are the same grey...
        assert!((none.at(0, 0) - none.at(0, 3)).abs() < 1e-4);
        // ...through the red filter, red is light and blue is dark.
        assert!(red.at(0, 0) > 0.5);
        assert!(red.at(0, 3) < 0.1);
        // Neutrals stay neutral-exposed under the filter in merge 4.
        let grey = mosaic(4, 4, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.18);
        assert_flat(&merge4(&grey, Weights::RED), 0.18, 2e-4);
    }

    #[test]
    fn red_filter_in_pixel_mode_turns_greys_into_dots() {
        let grey = mosaic(4, 4, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.18);
        let p = pixel(&grey, Weights::RED);
        assert!((p.at(0, 0) - 0.18).abs() < 2e-4); // red site
        assert!(p.at(0, 1) < 0.02); // green site
        assert!(p.at(1, 1) < 0.005); // blue site
    }

    #[test]
    fn custom_weights_follow_the_formula() {
        let cfa = mosaic(
            2,
            2,
            RGGB,
            [[0.0; 2]; 2],
            [1.0, 1.0, 1.0],
            |_, _, c| match c {
                Red => 0.8,
                Green => 0.4,
                Blue => 0.2,
            },
        );
        let w = Weights {
            r: 0.5,
            g: 2.0,
            b: 1.0,
        };
        let expected = (0.5 * 0.8 + 2.0 * 0.4 + 1.0 * 0.2) / 3.5;
        assert!((merge4(&cfa, w).at(0, 0) - expected).abs() < 1e-4);
    }

    // ---- pixel with local gains ----

    /// Block means of a full-size image: one value per CFA-aligned 2×2 block.
    fn block_means(img: &MonoImage) -> Vec<f32> {
        let (w, h) = (img.width / 2, img.height / 2);
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (r, c) = (2 * y, 2 * x);
                out.push(
                    (img.at(r, c) + img.at(r, c + 1) + img.at(r + 1, c) + img.at(r + 1, c + 1))
                        / 4.0,
                );
            }
        }
        out
    }

    #[test]
    fn pixel_local_keeps_flat_grey_flat() {
        for pattern in [
            RGGB,
            [[Green, Red], [Blue, Green]],
            [[Blue, Green], [Green, Red]],
            [[Green, Blue], [Red, Green]],
        ] {
            let cfa = mosaic(16, 12, pattern, BLACK, DAYLIGHT, |_, _, _| 0.18);
            assert_flat(&pixel_local(&cfa, Weights::NONE), 0.18, 5e-4);
        }
    }

    #[test]
    fn pixel_local_removes_the_grid_on_a_saturated_colour() {
        // A flat orange that pixel mode turns into a strong grid.
        let orange = |_: usize, _: usize, c: Color| match c {
            Red => 0.6,
            Green => 0.2,
            Blue => 0.05,
        };
        let cfa = mosaic(24, 24, RGGB, BLACK, DAYLIGHT, orange);
        let p = pixel(&cfa, Weights::NONE);
        assert!(
            (p.at(0, 0) - p.at(1, 1)).abs() > 0.3,
            "pixel mode shows a grid"
        );
        // Every site reads merge 4's tone for that colour.
        let m = merge4(&cfa, Weights::NONE).at(0, 0);
        assert_flat(&pixel_local(&cfa, Weights::NONE), m, 1e-3);
    }

    #[test]
    fn pixel_local_matches_merge4_tones_block_by_block() {
        // A slow colour ramp: red on the left, blue on the right.
        let cfa = mosaic(64, 16, RGGB, BLACK, DAYLIGHT, |_, c, color| {
            let t = c as f32 / 63.0;
            match color {
                Red => 0.5 * (1.0 - t) + 0.05,
                Green => 0.15,
                Blue => 0.5 * t + 0.05,
            }
        });
        let m = merge4(&cfa, Weights::NONE);
        let local = block_means(&pixel_local(&cfa, Weights::NONE));
        // Away from the frame edge, where the smoothing is one-sided and
        // shifts the gain inward along a colour gradient.
        let edge = (3.0 * LOCAL_GAIN_REACH / 2.0).ceil() as usize;
        for y in 0..m.height {
            for x in edge..m.width - edge {
                let i = y * m.width + x;
                let (a, b) = (local[i], m.data[i]);
                assert!((a - b).abs() < 1e-3, "block {i}: {a} != {b}");
            }
        }
    }

    #[test]
    fn pixel_local_keeps_single_photosite_detail() {
        let base = mosaic(32, 32, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.2);
        let mut poked = base.clone();
        // Brighten one photosite, the blue at (15, 17).
        poked.samples[15 * 32 + 17] += 2000;
        let (a, b) = (
            pixel_local(&base, Weights::NONE),
            pixel_local(&poked, Weights::NONE),
        );
        let jump = b.at(15, 17) - a.at(15, 17);
        assert!(jump > 0.1, "the poked site itself changes a lot: {jump}");
        // Neighbours only move through the smooth gain field, by far less.
        for r in 0..32 {
            for c in 0..32 {
                if (r, c) != (15, 17) {
                    let d = (b.at(r, c) - a.at(r, c)).abs();
                    assert!(d < jump / 10.0, "({r},{c}) moved {d}");
                }
            }
        }
    }

    #[test]
    fn pixel_local_has_no_fringe_along_colour_edges() {
        // Left: bright pale blue, like jeans in sun. Right: dark saturated
        // red, like a shaded red bush. Brightness-weighted gains used to give
        // the dark side the bright side's gains: a dotted fringe.
        let cfa = mosaic(64, 16, RGGB, BLACK, DAYLIGHT, |_, c, color| {
            match (c < 32, color) {
                (true, Red) => 0.35,
                (true, Green) => 0.55,
                (true, Blue) => 0.7,
                (false, Red) => 0.06,
                (false, Green) => 0.012,
                (false, Blue) => 0.008,
            }
        });
        let out = pixel_local(&cfa, Weights::NONE);
        let m = merge4(&cfa, Weights::NONE);
        // Every photosite on either side, right up to the edge, reads its
        // block's merge 4 tone.
        for r in 0..16 {
            for c in 0..64 {
                let (v, want) = (out.at(r, c), m.at(r / 2, c / 2));
                assert!(
                    (v - want).abs() < 0.03 * want,
                    "({r},{c}) = {v}, merge 4 = {want}"
                );
            }
        }
    }

    #[test]
    fn pixel_local_weak_channel_noise_does_not_become_dots() {
        // A deep red lamp: blue sites see almost nothing, and their noise
        // swings either side of black. Their local gain is huge.
        let mut cfa = mosaic(32, 32, RGGB, BLACK, DAYLIGHT, |_, _, c| match c {
            Red => 0.5,
            Green => 0.02,
            Blue => 0.0,
        });
        for r in (1..32).step_by(2) {
            for c in (1..32).step_by(2) {
                // ±12 DN of noise on every blue site.
                let s = &mut cfa.samples[r * 32 + c];
                *s = if (r / 2 + c / 2) % 2 == 0 {
                    *s + 12
                } else {
                    *s - 12
                };
            }
        }
        let out = pixel_local(&cfa, Weights::NONE);
        let m = merge4(&cfa, Weights::NONE);
        for r in (1..32).step_by(2) {
            for c in (1..32).step_by(2) {
                let (v, want) = (out.at(r, c), m.at(r / 2, c / 2));
                assert!(
                    (v - want).abs() < 0.01,
                    "blue ({r},{c}) = {v}, merge 4 = {want}"
                );
            }
        }
    }

    #[test]
    fn pixel_local_blown_neutral_highlights_are_uniform_white() {
        let cfa = mosaic(12, 12, RGGB, BLACK, DAYLIGHT, |_, _, _| 4.0);
        assert_flat(&pixel_local(&cfa, Weights::NONE), 1.0, 0.0);
    }

    #[test]
    fn pixel_local_has_no_halo_next_to_blown_highlights() {
        // Left: blown neutral. Right: flat saturated colour.
        let cfa = mosaic(48, 16, RGGB, BLACK, DAYLIGHT, |_, c, color| {
            if c < 24 {
                4.0
            } else {
                match color {
                    Red => 0.5,
                    Green => 0.15,
                    Blue => 0.05,
                }
            }
        });
        let m = merge4(&cfa, Weights::NONE);
        let expected = m.at(0, m.width - 1);
        let out = pixel_local(&cfa, Weights::NONE);
        for r in 0..16 {
            for c in 24..48 {
                let v = out.at(r, c);
                assert!(
                    (v - expected).abs() < 5e-3,
                    "({r},{c}) = {v}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn pixel_local_red_filter_keeps_greys_flat() {
        // Unlike pixel mode, a filter doesn't turn greys into dots.
        let grey = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.18);
        assert_flat(&pixel_local(&grey, Weights::RED), 0.18, 5e-4);
    }

    #[test]
    fn pixel_local_is_full_size_even_when_odd() {
        let cfa = mosaic(9, 7, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.3);
        let out = pixel_local(&cfa, Weights::NONE);
        assert_eq!((out.width, out.height), (9, 7));
        assert_flat(&out, 0.3, 5e-4);
    }

    #[test]
    fn pixel_local_keeps_below_black_noise() {
        let mut cfa = mosaic(8, 8, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.0);
        cfa.samples.iter_mut().for_each(|s| *s -= 20);
        let out = pixel_local(&cfa, Weights::NONE);
        assert!(out.data.iter().all(|&v| v < 0.0 && v.is_finite()));
    }

    #[test]
    fn pixel_local_partly_blown_colour_has_no_grid() {
        // A red light so bright red clips but green and blue don't.
        let cfa = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, c| match c {
            Red => 3.0,
            Green => 0.3,
            Blue => 0.2,
        });
        let m = merge4(&cfa, Weights::NONE).at(0, 0);
        assert!(m < 1.0, "the light is not white in merge 4 either: {m}");
        assert_flat(&pixel_local(&cfa, Weights::NONE), m, 1e-4);
    }

    #[test]
    fn pixel_edge_keeps_flat_grey_flat() {
        for pattern in [
            RGGB,
            [[Green, Red], [Blue, Green]],
            [[Blue, Green], [Green, Red]],
            [[Green, Blue], [Red, Green]],
        ] {
            let cfa = mosaic(24, 20, pattern, BLACK, DAYLIGHT, |_, _, _| 0.18);
            assert_flat(&pixel_edge(&cfa, Weights::NONE), 0.18, 5e-4);
        }
    }

    #[test]
    fn pixel_edge_removes_the_grid_on_a_saturated_colour() {
        let orange = |_: usize, _: usize, c: Color| match c {
            Red => 0.6,
            Green => 0.2,
            Blue => 0.05,
        };
        let cfa = mosaic(24, 24, RGGB, BLACK, DAYLIGHT, orange);
        let m = merge4(&cfa, Weights::NONE).at(0, 0);
        assert_flat(&pixel_edge(&cfa, Weights::NONE), m, 1e-3);
    }

    #[test]
    fn pixel_edge_follows_a_colour_step() {
        // Orange on the left, blue on the right, a sharp step at column 32.
        let cfa = mosaic(64, 24, RGGB, BLACK, DAYLIGHT, |_, c, color| {
            let left = c < 32;
            match color {
                Red => {
                    if left {
                        0.6
                    } else {
                        0.05
                    }
                }
                Green => 0.2,
                Blue => {
                    if left {
                        0.05
                    } else {
                        0.6
                    }
                }
            }
        });
        let m = merge4(&cfa, Weights::NONE);
        let (l, r) = (m.at(0, 0), m.at(0, m.width - 1));
        let worst = |img: &MonoImage| {
            let mut e = 0f32;
            for row in 4..20 {
                for c in (26..30).chain(34..38) {
                    let want = if c < 32 { l } else { r };
                    e = e.max((img.at(row, c) - want).abs());
                }
            }
            e
        };
        let edge = worst(&pixel_edge(&cfa, Weights::NONE));
        assert!(edge < 1e-3, "pixel-edge is {edge} off next to the step");
    }

    #[test]
    fn pixel_edge_blown_neutral_highlights_are_uniform_white() {
        let cfa = mosaic(12, 12, RGGB, BLACK, DAYLIGHT, |_, _, _| 4.0);
        assert_flat(&pixel_edge(&cfa, Weights::NONE), 1.0, 0.0);
    }

    #[test]
    fn pixel_edge_partly_blown_colour_takes_merge4() {
        let cfa = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, c| match c {
            Red => 3.0,
            Green => 0.3,
            Blue => 0.2,
        });
        let m = merge4(&cfa, Weights::NONE).at(0, 0);
        assert_flat(&pixel_edge(&cfa, Weights::NONE), m, 1e-6);
    }

    #[test]
    fn pixel_edge_red_filter_keeps_greys_flat() {
        let grey = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.18);
        assert_flat(&pixel_edge(&grey, Weights::RED), 0.18, 5e-4);
    }

    #[test]
    fn pixel_edge_is_full_size_even_when_odd() {
        let cfa = mosaic(9, 7, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.3);
        let out = pixel_edge(&cfa, Weights::NONE);
        assert_eq!((out.width, out.height), (9, 7));
        assert_flat(&out, 0.3, 5e-4);
    }

    #[test]
    fn pixel_edge_below_black_noise_is_finite() {
        let mut cfa = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.0);
        cfa.samples
            .iter_mut()
            .enumerate()
            .for_each(|(i, s)| *s -= (i * 7 % 23) as u16);
        let out = pixel_edge(&cfa, Weights::NONE);
        assert!(out.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn round2_experimental_modes_keep_core_invariants() {
        let grey = mosaic(24, 24, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.18);
        let orange = mosaic(24, 24, RGGB, BLACK, DAYLIGHT, |_, _, c| match c {
            Red => 0.6,
            Green => 0.2,
            Blue => 0.05,
        });
        let orange_m = merge4(&orange, Weights::NONE).at(0, 0);
        let blown = mosaic(12, 12, RGGB, BLACK, DAYLIGHT, |_, _, _| 4.0);
        let odd = mosaic(9, 7, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.3);
        let mut dark = mosaic(16, 16, RGGB, BLACK, DAYLIGHT, |_, _, _| 0.0);
        dark.samples
            .iter_mut()
            .enumerate()
            .for_each(|(i, s)| *s -= (i * 7 % 23) as u16);

        type MonoFn = fn(&CfaImage, Weights) -> MonoImage;
        let fns: [(&str, MonoFn); 3] = [
            ("pixel_mdl", pixel_mdl),
            ("pixel_photon", pixel_photon),
            ("pixel_hdr", pixel_hdr),
        ];
        for (name, f) in fns {
            assert_flat(&f(&grey, Weights::NONE), 0.18, 5e-4);
            assert_flat(&f(&grey, Weights::RED), 0.18, 5e-4);
            assert_flat(&f(&orange, Weights::NONE), orange_m, 1e-3);
            assert_flat(&f(&blown, Weights::NONE), 1.0, 1e-4);
            let o = f(&odd, Weights::NONE);
            assert_eq!((o.width, o.height), (9, 7), "{name}");
            assert_flat(&o, 0.3, 5e-4);
            assert!(
                f(&dark, Weights::NONE).data.iter().all(|v| v.is_finite()),
                "{name} non-finite on below-black"
            );
        }
    }

    #[test]
    fn pixel_hdr_recovers_partially_clipped_red_highlight_above_merge4() {
        // Red clips at 1.0 in raw units while Green/Blue remain unclipped inside a
        // bright warm light surrounded by an unclipped halo of the same hue.
        let cfa = mosaic(32, 32, RGGB, BLACK, DAYLIGHT, |r, c, color| {
            let d = ((r as f32 - 16.0).hypot(c as f32 - 16.0)).max(0.0);
            let scale = if d < 4.0 { 3.5 } else { 1.2 };
            match color {
                Red => scale * 1.0,
                Green => scale * 0.1,
                Blue => scale * 0.04,
            }
        });
        let hdr = pixel_hdr(&cfa, Weights::NONE);
        let edge = pixel_edge(&cfa, Weights::NONE);
        // Inside the clipped core (R clipped, G & B unclipped), hdr recovers the
        // higher true brightness instead of capping Red at 1.0 as merge4 does.
        assert!(
            hdr.at(16, 16) > edge.at(16, 16) + 0.1,
            "hdr {} vs edge {}",
            hdr.at(16, 16),
            edge.at(16, 16)
        );
    }
}
