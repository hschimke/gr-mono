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
    let sum = weights.r + weights.g + weights.b;
    let n = cfa.neutral_unit();
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / sum;

    // Fold weight, green averaging, normalisation and white point into one
    // factor per 2×2 position.
    let scales = cfa.scales();
    let mut coef = [[0f32; 2]; 2];
    for (r, row) in coef.iter_mut().enumerate() {
        for (c, k) in row.iter_mut().enumerate() {
            let color = cfa.pattern[r][c];
            let share = match color {
                crate::Color::Green => weights.g / 2.0,
                _ => weights.of(color),
            };
            *k = share / (sum * m_white) * scales[r][c];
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
}
