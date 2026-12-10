//! The maths behind [`crate::mono::pixel_photon`]: quantum photon-thinning
//! inversion (Gamma–Poisson conjugacy in real electron counts), ported from
//! `experiments/moire/moire/ideas/photon.py` and `experiments/moire/moire/noise.py`.
//!
//! A Bayer dye destroys `(1 − p_c)` of incoming photons as heat; by the
//! Poisson Thinning Theorem those destroyed photons are independent of the
//! surviving ones `N_obs`. Estimating the frame's Poisson–Gaussian noise
//! parameters `(a, b)` (`var(v) = a + b·max(v, 0)`) from same-colour second
//! differences recovers the electron scale `g = 1 / b`. Each site then keeps
//! its real photons unscaled and completes only the absorbed fraction from its
//! Gamma–Poisson posterior, preserving clean frames and high-contrast detail
//! while cutting weak-channel and shadow noise without ad-hoc smoothing.

use crate::edge::{
    carriers_to_mono, edge_products, for_rows, from_products, median, mirror, ratios, RATIO_TRUST,
};
use crate::{CfaImage, Color, Weights};

const SIG_BOOST: f32 = 8.0;
const CV_MIN: f32 = 0.02;
const NOISE_BINS: usize = 16;

/// Robust fit of `(a, b)` for `var(v) = a + b·max(v, 0)` from same-colour
/// horizontal second differences, matching `experiments/moire/moire/noise.py`.
pub(crate) fn estimate_noise(cfa: &CfaImage) -> (f64, f64) {
    let (w, h) = (cfa.width, cfa.height);
    // Stride large frames to keep memory small while matching exact counts on crops.
    let stride = if w * h > 512 * 512 { 4 } else { 1 };
    let mut pairs: Vec<(f32, f32)> = Vec::new();
    for pr in 0..2 {
        for pc in 0..2 {
            let mut y = pr;
            while y < h {
                let mut x = pc + 2;
                while x + 2 < w {
                    let s0 = cfa.samples[y * w + (x - 2)] as f32;
                    let s1 = cfa.samples[y * w + x] as f32;
                    let s2 = cfa.samples[y * w + (x + 2)] as f32;
                    if s0 < cfa.white && s1 < cfa.white && s2 < cfa.white {
                        let v0 = cfa.normalised(y, x - 2);
                        let v1 = cfa.normalised(y, x);
                        let v2 = cfa.normalised(y, x + 2);
                        let res = v1 - 0.5 * (v0 + v2);
                        pairs.push((v1, res * res / 1.5));
                    }
                    x += 2 * stride;
                }
                y += 2 * stride;
            }
        }
    }
    if pairs.len() < 100 {
        return (0.0, 0.0);
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let n = pairs.len();
    let mut xs = Vec::with_capacity(NOISE_BINS);
    let mut ys = Vec::with_capacity(NOISE_BINS);
    for bin in 0..NOISE_BINS {
        let lo = (bin * n) / NOISE_BINS;
        let hi = ((bin + 1) * n) / NOISE_BINS;
        if hi.saturating_sub(lo) < 20 {
            continue;
        }
        let slice = &pairs[lo..hi];
        let lx: Vec<f32> = slice.iter().map(|p| p.0).collect();
        let vy: Vec<f32> = slice.iter().map(|p| p.1).collect();
        xs.push(median(&lx) as f64);
        ys.push(median(&vy) as f64 / 0.4549);
    }
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    // Ordinary least squares for y = a + b * max(x, 0)
    let m = xs.len() as f64;
    let (mut sx, mut sxx, mut sy, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(&ys) {
        let xp = x.max(0.0);
        sx += xp;
        sxx += xp * xp;
        sy += y;
        sxy += xp * y;
    }
    let det = m * sxx - sx * sx;
    let (a, b) = if det.abs() > 1e-18 {
        let b = (m * sxy - sx * sy) / det;
        let a = (sy - b * sx) / m;
        if b < 0.0 {
            let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
            (median(&ys32) as f64, 0.0)
        } else {
            (a, b)
        }
    } else {
        let ys32: Vec<f32> = ys.iter().map(|&v| v as f32).collect();
        (median(&ys32) as f64, 0.0)
    };
    (a.max(0.0), b.max(0.0))
}

/// Separable 3×3 box filter with mirror borders (matching `scipy.ndimage.uniform_filter(3, mode='mirror')`).
fn box3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut rows = vec![0f32; src.len()];
    for_rows(&mut rows, w, |y, out| {
        let line = &src[y * w..][..w];
        for (x, o) in out.iter_mut().enumerate() {
            let xm = mirror(x as isize - 1, w);
            let xp = mirror(x as isize + 1, w);
            *o = (line[xm] + line[x] + line[xp]) / 3.0;
        }
    });
    let mut out = vec![0f32; src.len()];
    for_rows(&mut out, w, |y, o| {
        let ym = &rows[mirror(y as isize - 1, h) * w..][..w];
        let y0 = &rows[y * w..][..w];
        let yp = &rows[mirror(y as isize + 1, h) * w..][..w];
        for x in 0..w {
            o[x] = (ym[x] + y0[x] + yp[x]) / 3.0;
        }
    });
    out
}

/// Every photosite's grey value in merge 4 units, before the clip rule and
/// the clamp at white.
pub(crate) fn photon_mono(cfa: &CfaImage, weights: Weights, ok: &[f32]) -> Vec<f32> {
    let (w, h) = (cfa.width, cfa.height);
    let (u, p, sg) = edge_products(cfa, ok);
    let (big_c1, big_c2, l_b) = from_products(&u, &p, w, h, &sg);

    let (a, b) = estimate_noise(cfa);
    // Clean / near-noiseless frames match pixel-edge identically.
    if a <= 1e-9 && b <= 1e-9 {
        return carriers_to_mono(cfa, weights, &u, &big_c1, &big_c2, &sg);
    }

    let (c1, c2, dark) = ratios(&p, w, h);
    let max_n = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let g_r = max_n / cfa.neutral[Color::Red.index()];
    let g_g = max_n / cfa.neutral[Color::Green.index()];
    let g_b = max_n / cfa.neutral[Color::Blue.index()];

    let mut s_b = vec![0f32; u.len()];
    let mut kappa_sum = vec![0f32; u.len()];
    let mut p_c = vec![0f32; u.len()];
    let mut p2_mean = vec![0f32; u.len()];

    for i in 0..u.len() {
        let (y, x) = (i / w, i % w);
        let f_r = (1.0 + c1[i] + c2[i]).max(0.0) / g_r;
        let f_g = (1.0 - c1[i]).max(0.0) / g_g;
        let f_b = (1.0 + c1[i] - c2[i]).max(0.0) / g_b;
        let ks = (f_r + f_g + f_b).max(1e-6);
        let f_site = match cfa.color_at(y, x) {
            Color::Red => f_r,
            Color::Green => f_g,
            Color::Blue => f_b,
        };
        kappa_sum[i] = ks;
        p_c[i] = (f_site / ks).clamp(0.0, 1.0);
        p2_mean[i] = ((f_r * f_r + f_g * f_g + f_b * f_b) / (3.0 * ks * ks)).max(0.05);
        s_b[i] = (ks * l_b[i]).max(0.0);
    }

    let mu_loc = box3(&s_b, w, h);
    let sq_diff: Vec<f32> = s_b
        .iter()
        .zip(&mu_loc)
        .map(|(&s, &m)| (s - m) * (s - m))
        .collect();
    let var_tot = box3(&sq_diff, w, h);

    let g_e = 1.0 / b.max(1e-8);
    let read_var = a * g_e * g_e;

    let n = cfa.neutral_unit();
    let w_sum = weights.r + weights.g + weights.b;
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / w_sum;
    let norm = w_sum * m_white;
    let (wr, wg, wb) = (weights.r / g_r, weights.g / g_g, weights.b / g_b);

    (0..u.len())
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let ks = kappa_sum[i] as f64;
            let mu_raw = (ks * p.base[i] as f64).max(0.0);
            let var_noise = (a + b * (mu_raw / 3.0)) / p2_mean[i] as f64;
            let var_struct = SIG_BOOST as f64 * (var_tot[i] as f64 - var_noise).max(0.0)
                + (CV_MIN as f64 * mu_raw).powi(2);

            let n_obs = cfa.normalised(y, x) as f64 * g_e;
            let mu_e = mu_raw * g_e;
            let vs_e = var_struct * g_e * g_e;
            let pc = p_c[i] as f64;
            let obs_var = pc * mu_e.max(0.0) + read_var;
            let gain = (pc * vs_e) / (pc * pc * vs_e + obs_var + 1e-12);
            let lam_post = mu_e + gain * (n_obs - pc * mu_e);
            let s_post_e = n_obs + (1.0 - pc) * lam_post;

            let f_wb = 1.0 + c1[i] * sg.s1(y, x) + c2[i] * sg.s2(y, x);
            let t_wb = if dark[i] || f_wb <= 0.0 {
                0.0
            } else {
                f_wb * f_wb / (f_wb * f_wb + RATIO_TRUST * RATIO_TRUST)
            };
            let l_post = ((s_post_e / g_e) / ks) as f32;
            let l_wb = t_wb * l_post + (1.0 - t_wb) * l_b[i];

            let mono_factor =
                wr * (1.0 + c1[i] + c2[i]) + wg * (1.0 - c1[i]) + wb * (1.0 + c1[i] - c2[i]);
            l_wb * mono_factor / norm
        })
        .collect()
}
