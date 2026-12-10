//! The conversion maths: CFA photosites to linear grey values.
//!
//! Every output value is a weighted sum of photosites from its own pixel or
//! its own CFA-aligned 2×2 block, nothing else. In both modes 1.0 is the
//! point where a neutral grey's first channel clips, and output is clamped
//! there. Values below 0 (noise under the black level) are kept.

use crate::{CfaImage, Weights};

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
fn for_each_row(data: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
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

/// Merge 4: one grey pixel per 2×2 block.
///
/// The two greens are averaged so each colour counts once:
/// `m = (w_R·r + w_G·(g1+g2)/2 + w_B·b) / (w_R + w_G + w_B)`. No white
/// balance gains are applied, so the light's colour shifts tones as it
/// would on a bare mono sensor. AsShotNeutral only sets the white point:
/// the value of `m` on a neutral grey when its first channel clips.
///
/// The output is half the input in each dimension, rounded down.
pub fn merge4(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (width, height) = (cfa.width / 2, cfa.height / 2);
    let share = merge4_shares(cfa, weights);
    let scales = cfa.scales();
    let mut coef = [[0f32; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            coef[r][c] = share[r][c] * scales[r][c];
        }
    }
    let black = cfa.black;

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
    cfa.pattern.map(|row| {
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
    let mut coef = [[0f32; 2]; 2];
    let mut range = [[0f32; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            let color = cfa.pattern[r][c];
            coef[r][c] = weights.of(color) * (max / n[color.index()]);
            range[r][c] = cfa.white - cfa.black[r][c];
        }
    }
    let black = cfa.black;
    let width = cfa.width;

    let mut data = vec![0f32; width * cfa.height];
    for_each_row(&mut data, width, |y, out| {
        let src = &cfa.samples[y * width..][..width];
        let (k, b, d) = (coef[y % 2], black[y % 2], range[y % 2]);
        for (x, (o, &s)) in out.iter_mut().zip(src).enumerate() {
            // Divide rather than multiply by a reciprocal, so a site exactly
            // at white gives exactly 1 and blown areas are perfectly flat.
            *o = (k[x % 2] * ((s as f32 - b[x % 2]) / d[x % 2])).min(1.0);
        }
    });
    MonoImage {
        width,
        height: cfa.height,
        data,
    }
}

/// How far, in 2×2 blocks, the local gains in [`pixel_local`] reach: the
/// Gaussian sigma of their smoothing. Smaller follows colour edges more
/// closely but takes more detail out of the photosites; larger leaves some
/// grid along colour edges. 2 blocks (4 photosites) worked best on real
/// GR IV files.
pub const LOCAL_GAIN_SIGMA: f32 = 2.0;

/// Keeps the local gains steady where a position saw almost no light: near
/// this much smoothed signal (on the 0..1 scale) they fade to the camera's
/// white-balance gains.
const LOCAL_GAIN_FLOOR: f32 = 1.0 / 4096.0;

/// Pixel by pixel with local gains: one grey pixel per photosite, with no
/// filter grid.
///
/// Two passes. The first computes merge 4 (`m`) and each 2×2 position's
/// photosites (`v_p`) on the block grid. Each is smoothed with a Gaussian
/// ([`LOCAL_GAIN_SIGMA`]) that skips blocks with a clipped photosite, so
/// blown highlights don't pull on their surroundings. The ratio gives each
/// position a gain field that varies slowly across the frame:
/// `k_p = G(m) / G(v_p)`. Where `G(v_p)` is near zero (within about
/// [`LOCAL_GAIN_FLOOR`]) the gain fades to `g_p`, the camera's
/// white-balance gain, rather than dividing noise by noise. The second pass
/// multiplies every photosite by its own gain: `p = min(1, k_p·v)`, except
/// in blocks with a clipped photosite, whose four sites all take merge 4's
/// value: with one channel blown the colour is unknown, and borrowed gains
/// would leave a grid inside coloured lights.
///
/// Fine detail still comes from each photosite alone; neighbours only set
/// the smooth gain. In an area of even colour every site reads merge 4's
/// value, so the grid is gone and tones match merge 4, filter weights
/// included. This is the one mode that uses neighbouring photosites: it
/// assumes colour changes more slowly than brightness, as demosaicing does.
pub fn pixel_local(cfa: &CfaImage, weights: Weights) -> MonoImage {
    let (bw, bh) = (cfa.width / 2, cfa.height / 2);
    let blocks = bw * bh;

    // Pass 1: on the block grid, each position's normalised value, merge 4
    // before its clamp at white, and which blocks have no clipped photosite.
    let scales = cfa.scales();
    let share = merge4_shares(cfa, weights);
    let mut v = [(); 4].map(|_| vec![0f32; blocks]);
    let mut m = vec![0f32; blocks];
    let mut ok = vec![1f32; blocks];
    for y in 0..bh {
        for x in 0..bw {
            let i = y * bw + x;
            for (p, vp) in v.iter_mut().enumerate() {
                let (r, c) = (p / 2, p % 2);
                let s = cfa.samples[(2 * y + r) * cfa.width + 2 * x + c] as f32;
                if s >= cfa.white {
                    ok[i] = 0.0;
                }
                vp[i] = (s - cfa.black[r][c]) * scales[r][c];
                m[i] += share[r][c] * vp[i];
            }
        }
    }

    let smooth = |a: &[f32]| -> Vec<f32> {
        let masked: Vec<f32> = a.iter().zip(&ok).map(|(a, w)| a * w).collect();
        blur(&masked, bw, bh, LOCAL_GAIN_SIGMA)
    };
    let num = smooth(&m);
    let max = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let eps = LOCAL_GAIN_FLOOR;
    let gains: Vec<Vec<f32>> = v
        .iter()
        .enumerate()
        .map(|(p, vp)| {
            let g = max / cfa.neutral[cfa.pattern[p / 2][p % 2].index()];
            smooth(vp)
                .iter()
                .zip(&num)
                .map(|(&d, &n)| {
                    // Trust the ratio where the position saw clear signal;
                    // fade to the white-balance gain where it saw almost none.
                    if d <= 0.0 {
                        return g;
                    }
                    let trust = d * d / (d * d + eps * eps);
                    trust * (n.max(0.0) / d) + (1.0 - trust) * g
                })
                .collect()
        })
        .collect();

    // Pass 2: every photosite times its own gain. Sites past the last whole
    // block (odd sizes) borrow the nearest block's gain. A block with a
    // clipped photosite has lost its colour, so no gain can be trusted
    // there: all four sites take merge 4's value instead.
    let width = cfa.width;
    let mut data = vec![0f32; width * cfa.height];
    for_each_row(&mut data, width, |r, out| {
        let by = (r / 2).min(bh - 1);
        let b = cfa.black[r % 2];
        for (c, o) in out.iter_mut().enumerate() {
            let bx = (c / 2).min(bw - 1);
            let i = by * bw + bx;
            if ok[i] == 0.0 {
                *o = m[i].min(1.0);
                continue;
            }
            let k = gains[(r % 2) * 2 + c % 2][i];
            // Divide, as pixel mode does, so a site at white gives exactly 1.
            let val = (cfa.samples[r * width + c] as f32 - b[c % 2]) / (cfa.white - b[c % 2]);
            *o = (k * val).min(1.0);
        }
    });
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
    // Sites past the last whole block (odd sizes) join the block before.
    let block = |r: usize, c: usize| (r / 2).min(bh - 1) * bw + (c / 2).min(bw - 1);
    let width = cfa.width;
    let ok: Vec<f32> = (0..width * cfa.height)
        .map(|i| {
            if clipped[block(i / width, i % width)] {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let mono = crate::edge::edge_mono(cfa, weights, &ok);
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
            pattern,
            black,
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
        let edge = (3.0 * LOCAL_GAIN_SIGMA).ceil() as usize;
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
    fn pixel_edge_follows_a_colour_step_closer_than_pixel_local() {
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
        let (edge, local) = (
            worst(&pixel_edge(&cfa, Weights::NONE)),
            worst(&pixel_local(&cfa, Weights::NONE)),
        );
        assert!(
            edge < local / 2.0,
            "pixel-edge {edge} vs pixel-local {local}"
        );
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
}
