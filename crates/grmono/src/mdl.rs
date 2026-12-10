//! The maths behind [`crate::mono::pixel_mdl`]: two-part MDL / autoregressive
//! 2D linear-predictive compressibility with brightness-invariant ratio Huber
//! TV, ported from `experiments/moire/moire/ideas/mdl.py`.
//!
//! Starting from [`crate::edge`]'s diffused carriers `(C1, C2)`, this
//! alternates:
//! 1. Fitting a mirror-symmetric 3-tap 2D linear predictor `P(L)` per tile
//!    (horizontal, vertical and diagonal averages summing to 1, with the
//!    diagonal weight capped at 0.4 so the predictor can follow fine periodic
//!    detail like weaves and zone plates without fitting a `(π, π)` Bayer
//!    checkerboard).
//! 2. Taking gradient steps on `(C1, C2)` that minimise the prediction
//!    residual `‖L − P(L)‖²` plus a ratio-domain Huber TV penalty on
//!    `C / base` (which is zero on constant-hue ramps and zone plates).

use crate::edge::{carriers_to_mono, edge_products, for_rows, from_products, mirror};
use crate::{CfaImage, Weights};

const OUTER_ITERS: usize = 3;
const INNER_ITERS: usize = 2;
const TILE: usize = 32;
const LAM_C: f32 = 0.002;
const STEP: f32 = 0.08;
const HUBER_DELTA: f32 = 0.02;

struct TileLpc {
    tx: usize,
    ah: Vec<f32>,
    av: Vec<f32>,
    ad: Vec<f32>,
}

fn fit_tile_lpc(l: &[f32], w: usize, h: usize) -> TileLpc {
    let tx = w.div_ceil(TILE);
    let ty = h.div_ceil(TILE);
    let n_tiles = tx * ty;
    let mut ah = vec![0.35f32; n_tiles];
    let mut av = vec![0.35f32; n_tiles];
    let mut ad = vec![0.30f32; n_tiles];

    for tr in 0..ty {
        let r0 = tr * TILE;
        let r1 = (r0 + TILE).min(h);
        for tc in 0..tx {
            let c0 = tc * TILE;
            let c1 = (c0 + TILE).min(w);
            let (mut s_hh, mut s_hv, mut s_vv) = (1e-3f64, 0.0f64, 1e-3f64);
            let (mut s_hy, mut s_vy) = (1e-3f64 * 0.35, 1e-3f64 * 0.35);

            for y in r0..r1 {
                let ym = mirror(y as isize - 1, h) * w;
                let y0 = y * w;
                let yp = mirror(y as isize + 1, h) * w;
                for x in c0..c1 {
                    let xm = mirror(x as isize - 1, w);
                    let xp = mirror(x as isize + 1, w);
                    let xh = 0.5 * (l[y0 + xm] as f64 + l[y0 + xp] as f64);
                    let xv = 0.5 * (l[ym + x] as f64 + l[yp + x] as f64);
                    let xd = 0.25
                        * (l[ym + xm] as f64
                            + l[ym + xp] as f64
                            + l[yp + xm] as f64
                            + l[yp + xp] as f64);
                    let dh = xh - xd;
                    let dv = xv - xd;
                    let dy = l[y0 + x] as f64 - xd;
                    s_hh += dh * dh;
                    s_hv += dh * dv;
                    s_vv += dv * dv;
                    s_hy += dh * dy;
                    s_vy += dv * dy;
                }
            }

            let det = s_hh * s_vv - s_hv * s_hv;
            let (mut a_h, mut a_v) = if det.abs() > 1e-18 {
                (
                    ((s_vv * s_hy - s_hv * s_vy) / det).clamp(-0.4, 1.2) as f32,
                    ((s_hh * s_vy - s_hv * s_hy) / det).clamp(-0.4, 1.2) as f32,
                )
            } else {
                (0.35, 0.35)
            };
            let mut a_d = 1.0 - a_h - a_v;
            if a_d > 0.4 {
                if a_h + a_v > 0.1 {
                    let s = 0.6 / (a_h + a_v);
                    a_h *= s;
                    a_v *= s;
                    a_d = 0.4;
                } else {
                    a_h = 0.3;
                    a_v = 0.3;
                    a_d = 0.4;
                }
            } else if a_d < -0.2 {
                a_d = -0.2;
                let rem = 1.2 - (a_h + a_v);
                a_h += 0.5 * rem;
                a_v += 0.5 * rem;
            }
            let idx = tr * tx + tc;
            ah[idx] = a_h;
            av[idx] = a_v;
            ad[idx] = a_d;
        }
    }
    TileLpc { tx, ah, av, ad }
}

fn apply_a(x: &[f32], w: usize, h: usize, lpc: &TileLpc) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for_rows(&mut out, w, |y, row| {
        let ym = mirror(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = mirror(y as isize + 1, h) * w;
        let tr = (y / TILE) * lpc.tx;
        for (col, o) in row.iter_mut().enumerate() {
            let xm = mirror(col as isize - 1, w);
            let xp = mirror(col as isize + 1, w);
            let xh = 0.5 * (x[y0 + xm] + x[y0 + xp]);
            let xv = 0.5 * (x[ym + col] + x[yp + col]);
            let xd = 0.25 * (x[ym + xm] + x[ym + xp] + x[yp + xm] + x[yp + xp]);
            let ti = tr + col / TILE;
            *o = x[y0 + col] - (lpc.ah[ti] * xh + lpc.av[ti] * xv + lpc.ad[ti] * xd);
        }
    });
    out
}

/// Negative gradient of `sum huber(|∇(c / base)|, HUBER_DELTA)` (Neumann borders).
fn huber_div_ratio(c: &[f32], base: &[f32], w: usize, h: usize) -> Vec<f32> {
    let r: Vec<f32> = c.iter().zip(base).map(|(&cv, &bv)| cv / bv).collect();
    let mut g = vec![0f32; r.len()];
    let d2 = HUBER_DELTA * HUBER_DELTA;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if x + 1 < w {
                let dx = r[i + 1] - r[i];
                let wx = dx / (dx * dx + d2).sqrt();
                g[i] += wx;
                g[i + 1] -= wx;
            }
            if y + 1 < h {
                let dy = r[i + w] - r[i];
                let wy = dy / (dy * dy + d2).sqrt();
                g[i] += wy;
                g[i + w] -= wy;
            }
        }
    }
    g
}

/// Every photosite's grey value in merge 4 units, before the clip rule and
/// the clamp at white.
pub(crate) fn mdl_mono(cfa: &CfaImage, weights: Weights, ok: &[f32]) -> Vec<f32> {
    let (w, h) = (cfa.width, cfa.height);
    let (u, p, sg) = edge_products(cfa, ok);
    let base: Vec<f32> = p.base.iter().map(|&v| v.max(0.02)).collect();
    let (mut c1, mut c2, _) = from_products(&u, &p, w, h, &sg);
    drop(p);

    let mut l = vec![0f32; u.len()];
    for _ in 0..OUTER_ITERS {
        for i in 0..u.len() {
            let (y, x) = (i / w, i % w);
            l[i] = u[i] - c1[i] * sg.s1(y, x) - c2[i] * sg.s2(y, x);
        }
        let lpc = fit_tile_lpc(&l, w, h);
        for _ in 0..INNER_ITERS {
            for i in 0..u.len() {
                let (y, x) = (i / w, i % w);
                l[i] = u[i] - c1[i] * sg.s1(y, x) - c2[i] * sg.s2(y, x);
            }
            let r = apply_a(&l, w, h, &lpc);
            let ar = apply_a(&r, w, h, &lpc);
            let hd1 = huber_div_ratio(&c1, &base, w, h);
            let hd2 = huber_div_ratio(&c2, &base, w, h);
            for i in 0..u.len() {
                let (y, x) = (i / w, i % w);
                let g1 = -ar[i] * sg.s1(y, x) - LAM_C * hd1[i] * base[i];
                let g2 = -ar[i] * sg.s2(y, x) - LAM_C * hd2[i] * base[i];
                c1[i] -= STEP * g1;
                c2[i] -= STEP * g2;
            }
        }
    }

    carriers_to_mono(cfa, weights, &u, &c1, &c2, &sg)
}
