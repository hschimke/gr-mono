//! The maths behind [`crate::mono::pixel_edge`]: edge-aware diffusion of
//! colour ratios, ported from the moiré experiment's method B
//! (`experiments/moire/moire/diffusion.py`, with its tuned settings).
//!
//! In the white-balanced domain `u = g_c·v` every photosite obeys
//! `u = L + C1·s1 + C2·s2`: luminance plus two colour carriers that flip sign
//! with the Bayer grid (`s1` is +1 on red and blue, −1 on green; `s2` is +1
//! on red, −1 on blue, 0 on green). Multiplying by a carrier and low-passing
//! moves each colour signal to baseband. Taken as *ratios* to luminance
//! (`c = LP(u·s) / LP(u)`) they stay constant under constant hue however the
//! brightness varies, so brightness detail is not mistaken for colour.
//!
//! The ratios are smoothed by Perona–Malik diffusion whose conductance falls
//! across hue edges, so colour is averaged widely where it is constant and
//! hardly at all across a colour boundary. Each site's luminance is then its
//! own value divided by its colour factor, `L = u / (1 + c1·s1 + c2·s2)`,
//! except where that factor is small: there the site's own value can't be
//! trusted and an additive estimate built from the neighbourhood takes over.
//! That is the one place this mode lets neighbours set a value; see
//! `docs/design.md`.
//!
//! Planes are row-major `f32`, `w`×`h`. Filters use mirror borders
//! (reflecting about the edge site), which keep the Bayer parity.

use crate::{CfaImage, CfaPattern, Color, Weights};

/// Explicit diffusion steps.
pub const DIFFUSION_ITERS: usize = 5;
/// Conductance scale: this times the median hue-gradient magnitude.
pub const KAPPA_MULT: f32 = 0.25;
/// Diffusion time step (stable below 0.25 on a 4-neighbour grid).
const DT: f32 = 0.2;
/// Colour factor below which a site's own value is distrusted.
pub(crate) const RATIO_TRUST: f32 = 0.2;
/// Low-passed luminance below which an area is treated as dark (no hue).
const DARK: f32 = 1e-4;
/// Gaussian sigma for the calmness of each C2 copy, in photosites.
const BLEND_SIGMA: f32 = 2.0;

const BINOMIAL9: [f32; 9] = [
    1.0 / 256.0,
    8.0 / 256.0,
    28.0 / 256.0,
    56.0 / 256.0,
    70.0 / 256.0,
    56.0 / 256.0,
    28.0 / 256.0,
    8.0 / 256.0,
    1.0 / 256.0,
];
pub(crate) const BINOMIAL3: [f32; 3] = [0.25, 0.5, 0.25];

/// Mirror an index into `0..n`, reflecting about the end sites (repeatedly,
/// for kernels longer than the image).
#[inline]
pub(crate) fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut j = i.rem_euclid(period);
    if j >= n as isize {
        j = period - j;
    }
    j as usize
}

/// Separable correlation with a symmetric odd kernel, mirror borders.
pub(crate) fn correlate(src: &[f32], w: usize, h: usize, k: &[f32]) -> Vec<f32> {
    let r = (k.len() / 2) as isize;
    let mut rows = vec![0f32; src.len()];
    for_rows(&mut rows, w, |y, out| {
        let line = &src[y * w..][..w];
        for (x, o) in out.iter_mut().enumerate() {
            let mut acc = 0f32;
            for (t, &kv) in k.iter().enumerate() {
                acc += kv * line[mirror(x as isize + t as isize - r, w)];
            }
            *o = acc;
        }
    });
    let mut out = vec![0f32; src.len()];
    for_rows(&mut out, w, |y, o| {
        for (t, &kv) in k.iter().enumerate() {
            let line = &rows[mirror(y as isize + t as isize - r, h) * w..][..w];
            for (a, &b) in o.iter_mut().zip(line) {
                *a += kv * b;
            }
        }
    });
    out
}

/// Low-pass normalised over the sites with `ok` = 1.
fn lowpass(a: &[f32], ok: &[f32], w: usize, h: usize, k: &[f32]) -> Vec<f32> {
    let num: Vec<f32> = a.iter().zip(ok).map(|(a, o)| a * o).collect();
    let num = correlate(&num, w, h, k);
    let den = correlate(ok, w, h, k);
    num.iter()
        .zip(&den)
        .map(|(n, d)| n / d.max(1e-12))
        .collect()
}

/// numpy's `gradient`: central differences inside, one-sided at the ends.
fn gradient(a: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let diff = |n: usize, i: usize, at: &dyn Fn(usize) -> f32| -> f32 {
        if n < 2 {
            0.0
        } else if i == 0 {
            at(1) - at(0)
        } else if i == n - 1 {
            at(n - 1) - at(n - 2)
        } else {
            (at(i + 1) - at(i - 1)) / 2.0
        }
    };
    let mut gy = vec![0f32; a.len()];
    let mut gx = vec![0f32; a.len()];
    for_rows(&mut gy, w, |y, out| {
        for (x, o) in out.iter_mut().enumerate() {
            *o = diff(h, y, &|r| a[r * w + x]);
        }
    });
    for_rows(&mut gx, w, |y, out| {
        for (x, o) in out.iter_mut().enumerate() {
            *o = diff(w, x, &|c| a[y * w + c]);
        }
    });
    (gy, gx)
}

/// scipy's `gaussian_filter` with mirror borders and its default 4σ reach.
fn gaussian(a: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut k: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let x = i as f32 - radius as f32;
            (-x * x / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    correlate(a, w, h, &k)
}

fn mean(a: &[f32]) -> f64 {
    a.iter().map(|&v| v as f64).sum::<f64>() / a.len().max(1) as f64
}

/// Blend the horizontal and vertical copies of C2 per site, trusting each by
/// how calm it is locally (inverse smoothed gradient energy).
fn blend_axes(ch: &[f32], cv: &[f32], w: usize, h: usize) -> Vec<f32> {
    let energy = |a: &[f32]| {
        let (gy, gx) = gradient(a, w, h);
        let e: Vec<f32> = gy.iter().zip(&gx).map(|(y, x)| y * y + x * x).collect();
        gaussian(&e, w, h, BLEND_SIGMA)
    };
    let (eh, ev) = (energy(ch), energy(cv));
    let eps = (1e-12 + 1e-6 * (mean(&eh) + mean(&ev))) as f32;
    (0..ch.len())
        .map(|i| {
            let (wh, wv) = (1.0 / (eh[i] + eps), 1.0 / (ev[i] + eps));
            (wh * ch[i] + wv * cv[i]) / (wh + wv)
        })
        .collect()
}

/// The low-passed products: luminance and the three demodulated carriers.
pub(crate) struct Products {
    pub(crate) base: Vec<f32>,
    pub(crate) p1: Vec<f32>,
    pub(crate) ph: Vec<f32>,
    pub(crate) pv: Vec<f32>,
}

/// Per-site Bayer signs: `s1`, `s2` and the two axis carriers `h`, `vv`
/// (with `s2 = (h + vv) / 2`).
pub(crate) struct Signs {
    pattern: CfaPattern,
    red: (usize, usize),
}

impl Signs {
    /// `pattern` must be 2×2 Bayer.
    pub(crate) fn new(pattern: &CfaPattern) -> Signs {
        let pattern = pattern.clone();
        let red = (0..4)
            .map(|p| (p / 2, p % 2))
            .find(|&(r, c)| pattern.at(r, c) == Color::Red)
            .unwrap_or((0, 0));
        Signs { pattern, red }
    }
    #[inline]
    pub(crate) fn s1(&self, y: usize, x: usize) -> f32 {
        if self.pattern.at(y, x) == Color::Green {
            -1.0
        } else {
            1.0
        }
    }
    #[inline]
    pub(crate) fn s2(&self, y: usize, x: usize) -> f32 {
        match self.pattern.at(y, x) {
            Color::Red => 1.0,
            Color::Blue => -1.0,
            Color::Green => 0.0,
        }
    }
    #[inline]
    fn h(&self, x: usize) -> f32 {
        if (x + 2 - self.red.1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }
    #[inline]
    fn vv(&self, y: usize) -> f32 {
        if (y + 2 - self.red.0).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }
}

fn products(u: &[f32], ok: &[f32], w: usize, h: usize, sg: &Signs, k: &[f32]) -> Products {
    let by = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        let t: Vec<f32> = (0..u.len()).map(|i| u[i] * f(i / w, i % w)).collect();
        lowpass(&t, ok, w, h, k)
    };
    Products {
        base: lowpass(u, ok, w, h, k),
        p1: by(&|y, x| sg.s1(y, x)),
        ph: by(&|_, x| 2.0 * sg.h(x)),
        pv: by(&|y, _| 2.0 * sg.vv(y)),
    }
}

/// Hue ratios `c1`, `c2` from low-passed products; zero where it's dark.
pub(crate) fn ratios(p: &Products, w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
    let dark: Vec<bool> = p.base.iter().map(|&b| b < DARK).collect();
    let den: Vec<f32> = p
        .base
        .iter()
        .zip(&dark)
        .map(|(&b, &d)| if d { 1.0 } else { b })
        .collect();
    let c1 = (0..den.len())
        .map(|i| if dark[i] { 0.0 } else { p.p1[i] / den[i] })
        .collect();
    let rh: Vec<f32> = p.ph.iter().zip(&den).map(|(a, d)| a / d).collect();
    let rv: Vec<f32> = p.pv.iter().zip(&den).map(|(a, d)| a / d).collect();
    let c2 = blend_axes(&rh, &rv, w, h)
        .into_iter()
        .zip(&dark)
        .map(|(c, &d)| if d { 0.0 } else { c })
        .collect();
    (c1, c2, dark)
}

/// `(C1, C2, L)`: luminance from the ratios, trusted by the size of each
/// site's colour factor; an additive estimate fills in weak sites.
pub(crate) fn from_products(
    u: &[f32],
    p: &Products,
    w: usize,
    h: usize,
    sg: &Signs,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (c1, c2, dark) = ratios(p, w, h);
    let p2 = blend_axes(&p.ph, &p.pv, w, h);
    let mut l = vec![0f32; u.len()];
    for i in 0..u.len() {
        let (y, x) = (i / w, i % w);
        let (s1, s2) = (sg.s1(y, x), sg.s2(y, x));
        let f = 1.0 + c1[i] * s1 + c2[i] * s2;
        let l_add = u[i] - p.p1[i] * s1 - p2[i] * s2;
        let l_mul = u[i] / if f.abs() < 1e-3 { 1e-3 } else { f };
        let t = if dark[i] || f <= 0.0 {
            0.0
        } else {
            f * f / (f * f + RATIO_TRUST * RATIO_TRUST)
        };
        l[i] = t * l_mul + (1.0 - t) * l_add;
    }
    let big_c1 = c1.iter().zip(&l).map(|(c, l)| c * l).collect();
    let big_c2 = c2.iter().zip(&l).map(|(c, l)| c * l).collect();
    (big_c1, big_c2, l)
}

/// Conductance `1 / (1 + |∇c|² / κ²)`, with κ from the median hue gradient.
fn conductance(c1: &[f32], c2: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (gy1, gx1) = gradient(c1, w, h);
    let (gy2, gx2) = gradient(c2, w, h);
    let e: Vec<f32> = (0..c1.len())
        .map(|i| gy1[i] * gy1[i] + gx1[i] * gx1[i] + gy2[i] * gy2[i] + gx2[i] * gx2[i])
        .collect();
    let kappa = KAPPA_MULT * median(&e).sqrt() + 1e-6;
    e.iter()
        .map(|&e| 1.0 / (1.0 + e / (kappa * kappa)))
        .collect()
}

/// numpy's median: the mean of the two middle values for an even count.
pub(crate) fn median(a: &[f32]) -> f32 {
    let mut v = a.to_vec();
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let hi = *v.select_nth_unstable_by(n / 2, f32::total_cmp).1;
    if n % 2 == 1 {
        return hi;
    }
    let lo = v[..n / 2].iter().copied().fold(f32::MIN, f32::max);
    ((lo as f64 + hi as f64) / 2.0) as f32
}

/// Explicit Perona–Malik steps with a fixed conductance, Neumann borders.
/// The conductance of each link is the mean of its two sites.
fn diffuse(f: &mut [f32], g: &[f32], w: usize, h: usize) {
    let mut d = vec![0f32; f.len()];
    for _ in 0..DIFFUSION_ITERS {
        d.iter_mut().for_each(|v| *v = 0.0);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x + 1 < w {
                    let flux = (g[i] + g[i + 1]) / 2.0 * (f[i + 1] - f[i]);
                    d[i] += flux;
                    d[i + 1] -= flux;
                }
                if y + 1 < h {
                    let flux = (g[i] + g[i + w]) / 2.0 * (f[i + w] - f[i]);
                    d[i] += flux;
                    d[i + w] -= flux;
                }
            }
        }
        f.iter_mut().zip(&d).for_each(|(v, d)| *v += DT * d);
    }
}

/// White-balanced photosites `u`, diffused carrier products `p`, and Bayer
/// signs `sg`: the shared front end of `pixel_edge` and its experimental
/// extensions (`pixel_mdl`, `pixel_photon`, `pixel_hdr`).
pub(crate) fn edge_products(cfa: &CfaImage, ok: &[f32]) -> (Vec<f32>, Products, Signs) {
    let (w, h) = (cfa.width, cfa.height);
    let sg = Signs::new(&cfa.pattern);
    let max = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let gain = |c: Color| max / cfa.neutral[c.index()];
    let u: Vec<f32> = (0..w * h)
        .map(|i| {
            let (y, x) = (i / w, i % w);
            cfa.normalised(y, x) * gain(cfa.color_at(y, x))
        })
        .collect();

    // Seed hue from the wide binomial, then a conductance from it.
    let (c1, c2) = {
        let seed = products(&u, ok, w, h, &sg, &BINOMIAL9);
        let (bc1, bc2, l) = from_products(&u, &seed, w, h, &sg);
        let safe = |l: f32| if l.abs() < 1e-4 { 1e-4 } else { l };
        let c1: Vec<f32> = bc1.iter().zip(&l).map(|(c, &l)| c / safe(l)).collect();
        let c2: Vec<f32> = bc2.iter().zip(&l).map(|(c, &l)| c / safe(l)).collect();
        (c1, c2)
    };
    let g = conductance(&c1, &c2, w, h);
    drop((c1, c2));

    // The narrow binomial kills the exact carriers; diffusion does the rest.
    let mut p = products(&u, ok, w, h, &sg, &BINOMIAL3);
    for f in [&mut p.base, &mut p.p1, &mut p.ph, &mut p.pv] {
        diffuse(f, &g, w, h);
    }
    (u, p, sg)
}

/// Convert white-balanced carriers `(C1, C2)` and white-balanced photosites
/// `u` to merge-4 mono units.
pub(crate) fn carriers_to_mono(
    cfa: &CfaImage,
    weights: Weights,
    u: &[f32],
    big_c1: &[f32],
    big_c2: &[f32],
    sg: &Signs,
) -> Vec<f32> {
    let w = cfa.width;
    let max = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let gain = |c: Color| max / cfa.neutral[c.index()];
    let n = cfa.neutral_unit();
    let sum = weights.r + weights.g + weights.b;
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / sum;
    let norm = sum * m_white;
    let (wr, wg, wb) = (
        weights.r / gain(Color::Red),
        weights.g / gain(Color::Green),
        weights.b / gain(Color::Blue),
    );
    (0..u.len())
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let (a, b) = (big_c1[i], big_c2[i]);
            let l = u[i] - a * sg.s1(y, x) - b * sg.s2(y, x);
            (wr * (l + a + b) + wg * (l - a) + wb * (l + a - b)) / norm
        })
        .collect()
}

/// Every photosite's grey value in merge 4 units, before the clip rule and
/// the clamp at white.
pub(crate) fn edge_mono(cfa: &CfaImage, weights: Weights, ok: &[f32]) -> Vec<f32> {
    let (w, h) = (cfa.width, cfa.height);
    let (u, p, sg) = edge_products(cfa, ok);
    let (big_c1, big_c2, _) = from_products(&u, &p, w, h, &sg);
    carriers_to_mono(cfa, weights, &u, &big_c1, &big_c2, &sg)
}

/// Runs `f(row_index, row)` over every row of a plane, on threads when the
/// `parallel` feature is on.
pub(crate) fn for_rows(
    data: &mut [f32],
    width: usize,
    f: impl Fn(usize, &mut [f32]) + Sync + Send,
) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_matches_scipy() {
        // scipy "mirror": d c b | a b c d | c b a
        let got: Vec<usize> = (-3..7).map(|i| mirror(i, 4)).collect();
        assert_eq!(got, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
    }

    #[test]
    fn median_matches_numpy() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }
}
