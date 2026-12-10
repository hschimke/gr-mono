//! Moiré experiment: dump a DNG's decoded CFA data for the Python prototypes.
//!
//!     cargo run --release -p grmono --example dump_cfa -- in.DNG out_dir [y,x,h,w]
//!
//! Writes `<stem>_v.npy` (f32 normalised photosites), `<stem>_clip.npy` (u8,
//! raw at or above white), `<stem>_pl.npy` (f32, Rust pixel-local before its
//! output is cropped), `<stem>_pe.npy` (f32, Rust pixel-edge run on the crop
//! alone, since its conductance scale is a whole-image median) and
//! `<stem>.json` (pattern, neutral, black, white, crop).
//! The crop origin is snapped down to even rows and columns.
//!
//!     cargo run --release -p grmono --example dump_cfa -- in.DNG out_dir --blocks
//!
//! writes `<stem>_blocks.npy` instead: f16, shape (5, H/2, W/2), the four
//! 2×2 positions' normalised values in pattern order, then 1.0 where the
//! block has a clipped photosite. Plus `<stem>.json`. No pixel-local or
//! pixel-edge outputs, so it is fast enough for every sample.

use grmono::{mono, CfaImage, Weights};
use std::io::Write;
use std::path::Path;

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let blocks = all.iter().any(|a| a == "--blocks");
    let args: Vec<String> = all.into_iter().filter(|a| a != "--blocks").collect();
    if args.len() < 2 {
        eprintln!("usage: dump_cfa <in.DNG> <out_dir> [y,x,h,w]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[0]).expect("read input");
    let cfa = grmono::decode_cfa(&bytes).expect("decode");
    let (mut y, mut x, mut h, mut w) = (0, 0, cfa.height, cfa.width);
    if let Some(c) = args.get(2) {
        let v: Vec<usize> = c.split(',').map(|s| s.parse().expect("crop")).collect();
        (y, x, h, w) = (v[0] & !1, v[1] & !1, v[2], v[3]);
        h = h.min(cfa.height - y);
        w = w.min(cfa.width - x);
    }
    let stem = Path::new(&args[0])
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let out = Path::new(&args[1]);
    std::fs::create_dir_all(out).expect("out dir");
    if blocks {
        write_blocks(&cfa, out, &stem);
        return;
    }

    let crop = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(w * h);
        for r in y..y + h {
            for c in x..x + w {
                v.push(f(r, c));
            }
        }
        v
    };
    let v = crop(&|r, c| cfa.normalised(r, c));
    let clip: Vec<u8> =
        crop(&|r, c| (cfa.samples[r * cfa.width + c] as f32 >= cfa.white) as u8 as f32)
            .into_iter()
            .map(|f| f as u8)
            .collect();
    let pl_full = mono::pixel_local(&cfa, Weights::default());
    let pl = crop(&|r, c| pl_full.at(r, c));
    let sub = CfaImage {
        width: w,
        height: h,
        samples: crop(&|r, c| cfa.samples[r * cfa.width + c] as f32)
            .into_iter()
            .map(|f| f as u16)
            .collect(),
        ..cfa.clone()
    };
    let pe = mono::pixel_edge(&sub, Weights::default()).data;

    write_npy(
        &out.join(format!("{stem}_v.npy")),
        "<f4",
        h,
        w,
        &f32_bytes(&v),
    );
    write_npy(&out.join(format!("{stem}_clip.npy")), "|u1", h, w, &clip);
    write_npy(
        &out.join(format!("{stem}_pl.npy")),
        "<f4",
        h,
        w,
        &f32_bytes(&pl),
    );
    write_npy(
        &out.join(format!("{stem}_pe.npy")),
        "<f4",
        h,
        w,
        &f32_bytes(&pe),
    );
    std::fs::write(out.join(format!("{stem}.json")), meta(&cfa, [y, x, h, w])).expect("json");
    println!("{stem}: {w}×{h} at ({y},{x}), pattern {:?}", cfa.pattern);
}

fn write_blocks(cfa: &CfaImage, out: &Path, stem: &str) {
    let (bh, bw) = (cfa.height / 2, cfa.width / 2);
    let mut data = Vec::with_capacity(5 * bh * bw * 2);
    for p in 0..4 {
        let (dy, dx) = (p / 2, p % 2);
        for by in 0..bh {
            for bx in 0..bw {
                let v = cfa.normalised(2 * by + dy, 2 * bx + dx);
                data.extend_from_slice(&f16_bits(v).to_le_bytes());
            }
        }
    }
    for by in 0..bh {
        for bx in 0..bw {
            let clipped = (0..4).any(|p| {
                let (r, c) = (2 * by + p / 2, 2 * bx + p % 2);
                cfa.samples[r * cfa.width + c] as f32 >= cfa.white
            });
            data.extend_from_slice(&f16_bits(clipped as u8 as f32).to_le_bytes());
        }
    }
    write_npy_shape(
        &out.join(format!("{stem}_blocks.npy")),
        "<f2",
        &format!("(5, {bh}, {bw})"),
        &data,
    );
    std::fs::write(
        out.join(format!("{stem}.json")),
        meta(cfa, [0, 0, cfa.height, cfa.width]),
    )
    .expect("json");
    println!("{stem}: blocks {bw}×{bh}");
}

/// IEEE half from f32, round to nearest even; enough for values in about
/// [-1, 2] with no NaN or infinity.
fn f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - exp);
        let half = m >> 13;
        let rem = m & 0x1fff;
        let r = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return sign | r as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let half = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    sign | r as u16
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn write_npy(path: &Path, descr: &str, h: usize, w: usize, data: &[u8]) {
    write_npy_shape(path, descr, &format!("({h}, {w})"), data);
}

fn write_npy_shape(path: &Path, descr: &str, shape: &str, data: &[u8]) {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Magic (6) + version (2) + length (2) + header + newline, to a multiple of 64.
    let total = (10 + header.len() + 1).div_ceil(64) * 64;
    header.push_str(&" ".repeat(total - 10 - header.len() - 1));
    header.push('\n');
    let mut f = std::fs::File::create(path).expect("create npy");
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(data).unwrap();
}

fn meta(cfa: &CfaImage, crop: [usize; 4]) -> String {
    assert!(cfa.pattern.is_bayer(), "dump_cfa handles Bayer files only");
    let p: Vec<usize> = cfa.pattern.colors.iter().map(|c| c.index()).collect();
    format!(
        "{{\"pattern\": [[{},{}],[{},{}]], \"neutral\": [{},{},{}], \"black\": [[{},{}],[{},{}]], \"white\": {}, \"crop\": [{},{},{},{}]}}\n",
        p[0], p[1], p[2], p[3],
        cfa.neutral[0], cfa.neutral[1], cfa.neutral[2],
        cfa.black[0], cfa.black[1], cfa.black[2], cfa.black[3],
        cfa.white, crop[0], crop[1], crop[2], crop[3]
    )
}
