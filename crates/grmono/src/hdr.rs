//! The maths behind [`crate::mono::pixel_hdr`]: CFA-as-HDR-bracket recovery of
//! partially clipped highlights, ported from
//! `experiments/moire/moire/ideas/hdr_clip.py`.
//!
//! On every unclipped 2×2 block this matches [`crate::mono::pixel_edge`]
//! identically. Where a block is partially clipped (at least one colour
//! channel still unclipped — 58–100% of clipped blocks on real GR IV shots),
//! chromaticity ratios `(c1, c2)` are diffused inward from bright interior
//! unclipped halos and the unclipped companion channel(s) supply smooth,
//! full-resolution highlight reconstruction instead of a blocky 2×2 merge-4
//! staircase.

use crate::edge::{
    carriers_to_mono, correlate, edge_products, from_products, ratios, BINOMIAL3,
};
use crate::{CfaImage, Color, Weights};

const DIFFUSE_STEPS: usize = 32;
const NEUTRAL_PULL: f32 = 0.05;
const BINOMIAL5: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// Every photosite's grey value in merge 4 units. Unlike `edge_mono`, this
/// already handles partially and fully clipped blocks directly (leaving
/// unclipped blocks identical to `pixel_edge`).
pub(crate) fn hdr_mono(
    cfa: &CfaImage,
    weights: Weights,
    ok: &[f32],
    merge4_fallback: &[f32],
) -> Vec<f32> {
    let (w, h) = (cfa.width, cfa.height);
    let (u, p, sg) = edge_products(cfa, ok);
    let (big_c1, big_c2, _) = from_products(&u, &p, w, h, &sg);
    let base_out = carriers_to_mono(cfa, weights, &u, &big_c1, &big_c2, &sg);

    let any_bad = ok.iter().any(|&v| v < 0.5);
    if !any_bad {
        return base_out;
    }

    let (c1_b, c2_b, _) = ratios(&p, w, h);
    // Only pin pixels whose full 3×3 BINOMIAL3 footprint was unclipped.
    let ok_smooth = correlate(ok, w, h, &BINOMIAL3);
    let known: Vec<bool> = ok_smooth.iter().map(|&v| v > 0.999).collect();
    let any_known = known.iter().any(|&k| k);

    let (c1_in, c2_in) = if !any_known {
        (vec![0f32; u.len()], vec![0f32; u.len()])
    } else {
        let w0: Vec<f32> = (0..u.len())
            .map(|i| {
                if known[i] {
                    let b = p.base[i].max(0.0);
                    b * b
                } else {
                    0.0
                }
            })
            .collect();
        let wc1_0: Vec<f32> = (0..u.len()).map(|i| w0[i] * c1_b[i]).collect();
        let wc2_0: Vec<f32> = (0..u.len()).map(|i| w0[i] * c2_b[i]).collect();

        let mut wt = w0.clone();
        let mut wc1 = wc1_0.clone();
        let mut wc2 = wc2_0.clone();
        for _ in 0..DIFFUSE_STEPS {
            wt = correlate(&wt, w, h, &BINOMIAL3);
            wc1 = correlate(&wc1, w, h, &BINOMIAL3);
            wc2 = correlate(&wc2, w, h, &BINOMIAL3);
            for i in 0..u.len() {
                if known[i] {
                    wt[i] = w0[i];
                    wc1[i] = wc1_0[i];
                    wc2[i] = wc2_0[i];
                }
            }
        }
        let c1_in: Vec<f32> = (0..u.len())
            .map(|i| wc1[i] / (wt[i] + NEUTRAL_PULL))
            .collect();
        let c2_in: Vec<f32> = (0..u.len())
            .map(|i| wc2[i] / (wt[i] + NEUTRAL_PULL))
            .collect();
        (c1_in, c2_in)
    };

    let mut w_site = vec![0f32; u.len()];
    let mut wl_site = vec![0f32; u.len()];
    let mut f_arr = vec![0f32; u.len()];
    let mut unclip = vec![false; u.len()];
    for i in 0..u.len() {
        let (y, x) = (i / w, i % w);
        let f = 1.0 + c1_in[i] * sg.s1(y, x) + c2_in[i] * sg.s2(y, x);
        f_arr[i] = f;
        let uc = (cfa.samples[i] as f32) < cfa.white;
        unclip[i] = uc;
        if uc && f > 0.1 {
            w_site[i] = f * f;
            wl_site[i] = f * u[i];
        }
    }

    let num = correlate(&wl_site, w, h, &BINOMIAL5);
    let den = correlate(&w_site, w, h, &BINOMIAL5);

    let max_n = cfa.neutral.iter().copied().fold(f32::MIN, f32::max);
    let gain = |c: Color| max_n / cfa.neutral[c.index()];
    let n = cfa.neutral_unit();
    let w_sum = weights.r + weights.g + weights.b;
    let m_white = (weights.r * n[0] + weights.g * n[1] + weights.b * n[2]) / w_sum;
    let norm = w_sum * m_white;
    let (wr, wg, wb) = (
        weights.r / gain(Color::Red),
        weights.g / gain(Color::Green),
        weights.b / gain(Color::Blue),
    );

    (0..u.len())
        .map(|i| {
            if ok[i] >= 0.5 {
                return base_out[i];
            }
            if den[i] <= 1e-6 {
                return merge4_fallback[i].max(1.0);
            }
            let l_comp = num[i] / den[i].max(1e-12);
            let l_rec = if unclip[i] {
                l_comp
            } else {
                l_comp.max(u[i] / f_arr[i].max(0.1))
            };
            let a = c1_in[i] * l_rec;
            let b = c2_in[i] * l_rec;
            (wr * (l_rec + a + b) + wg * (l_rec - a) + wb * (l_rec + a - b)) / norm
        })
        .collect()
}
