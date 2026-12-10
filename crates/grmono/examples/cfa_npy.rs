//! Moiré experiment: run grmono's full-size modes on CFA data from Python.
//!
//!     cargo run --release -p grmono --example cfa_npy -- <dir> <stem>...
//!
//! Reads `<stem>_v.npy` (`<f4`, 2D, normalised photosites, may be below 0),
//! `<stem>_clip.npy` (`|u1`, 1 where clipped) and `<stem>.json` (`pattern`
//! as [[r0c0, r0c1], [r1c0, r1c1]] with 0 = R, 1 = G, 2 = B, and
//! `neutral`). Writes `<stem>_rpl.npy` (pixel-local) and `<stem>_rpe.npy`
//! (pixel-edge), both `<f4`.
//!
//! Values are quantised as `round(v·56000) + 1024` with black 1024 and white
//! 57024, so the modes see what a 16-bit raw would hold. The headroom keeps
//! values above white (up to about 1.15), which real clipped sites have and
//! merge 4's clipped-block rule uses. A site flagged clipped is raised to
//! white if it was below.

use grmono::{mono, CfaImage, CfaPattern, Color, Weights};
use std::io::Write;
use std::path::Path;

const BLACK: f32 = 1024.0;
const WHITE: f32 = 57024.0;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: cfa_npy <dir> <stem>...");
        std::process::exit(2);
    }
    let dir = Path::new(&args[0]);
    for stem in &args[1..] {
        run(dir, stem);
    }
}

fn run(dir: &Path, stem: &str) {
    let (h, w, v) = read_npy(&dir.join(format!("{stem}_v.npy")), "<f4");
    let (_, _, clip) = read_npy(&dir.join(format!("{stem}_clip.npy")), "|u1");
    let json = std::fs::read_to_string(dir.join(format!("{stem}.json"))).expect("json");
    let nums = numbers_after(&json, "\"pattern\"", 4);
    let neutral = numbers_after(&json, "\"neutral\"", 3);
    let col = |i: f64| match i as u8 {
        0 => Color::Red,
        1 => Color::Green,
        _ => Color::Blue,
    };
    let pattern = CfaPattern::bayer([[col(nums[0]), col(nums[1])], [col(nums[2]), col(nums[3])]]);
    let samples: Vec<u16> = (0..h * w)
        .map(|i| {
            let f = f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap());
            let q = ((f * (WHITE - BLACK)).round() + BLACK).clamp(0.0, 65535.0);
            if clip[i] != 0 {
                q.max(WHITE) as u16
            } else {
                q.min(WHITE - 1.0) as u16
            }
        })
        .collect();
    let cfa = CfaImage {
        width: w,
        height: h,
        samples,
        pattern,
        black: vec![BLACK; 4],
        white: WHITE,
        neutral: [neutral[0] as f32, neutral[1] as f32, neutral[2] as f32],
    };
    let pl = mono::pixel_local(&cfa, Weights::default());
    let pe = mono::pixel_edge(&cfa, Weights::default());
    let pmdl = mono::pixel_mdl(&cfa, Weights::default());
    let pph = mono::pixel_photon(&cfa, Weights::default());
    let phdr = mono::pixel_hdr(&cfa, Weights::default());
    let full = |m: &mono::MonoImage| -> Vec<u8> {
        (0..h)
            .flat_map(|r| (0..w).map(move |c| (r, c)))
            .flat_map(|(r, c)| m.at(r, c).to_le_bytes())
            .collect()
    };
    write_npy(&dir.join(format!("{stem}_rpl.npy")), h, w, &full(&pl));
    write_npy(&dir.join(format!("{stem}_rpe.npy")), h, w, &full(&pe));
    write_npy(&dir.join(format!("{stem}_rmdl.npy")), h, w, &full(&pmdl));
    write_npy(&dir.join(format!("{stem}_rph.npy")), h, w, &full(&pph));
    write_npy(&dir.join(format!("{stem}_rhdr.npy")), h, w, &full(&phdr));
}

/// The first `n` numbers after `key` in a flat JSON text.
fn numbers_after(json: &str, key: &str, n: usize) -> Vec<f64> {
    let rest = &json[json.find(key).expect("key") + key.len()..];
    rest.split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E'))
        .filter(|s| !s.is_empty() && s.parse::<f64>().is_ok())
        .take(n)
        .map(|s| s.parse().unwrap())
        .collect()
}

fn read_npy(path: &Path, descr: &str) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(path).expect("read npy");
    assert_eq!(&b[..6], b"\x93NUMPY", "not an npy file");
    let (hl, start) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&b[start..start + hl]).unwrap();
    assert!(
        header.contains(descr),
        "{path:?}: want {descr}, header {header}"
    );
    assert!(header.contains("'fortran_order': False"));
    let s = &header[header.find("'shape': (").unwrap() + 10..];
    let dims: Vec<usize> = s[..s.find(')').unwrap()]
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    (dims[0], dims[1], b[start + hl..].to_vec())
}

fn write_npy(path: &Path, h: usize, w: usize, data: &[u8]) {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}), }}");
    let total = (10 + header.len() + 1).div_ceil(64) * 64;
    header.push_str(&" ".repeat(total - 10 - header.len() - 1));
    header.push('\n');
    let mut f = std::fs::File::create(path).expect("create npy");
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(data).unwrap();
}
