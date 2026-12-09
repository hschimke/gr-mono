//! Writes synthetic colour DNGs and their mono conversions, for checking the
//! output format in `dng_validate`, Lightroom and Apple Photos before any
//! real GR IV file is involved (design step 1).
//!
//!     cargo run -p grmono --example synthetic --features synth -- <out-dir> [full]
//!
//! With `full`, the frame is GR IV-sized (about 26MP) instead of 1MP.
//!
//! The scene is a flat 18% grey frame with a horizontal ramp from black to
//! two stops over white along the bottom, and red, green and blue patches.

use grmono::synth::SynthDng;
use grmono::{convert, Color, Mode, Options, Weights};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("usage: synthetic <out-dir>")?,
    );
    std::fs::create_dir_all(&dir)?;

    let full = std::env::args().nth(2).as_deref() == Some("full");
    let (w, h) = if full {
        (6260u32, 4176u32)
    } else {
        (1204, 804)
    };
    let mut s = SynthDng::new(w, h);
    s.crop = Some(([8, 8], [w - 20, h - 20]));
    let (aw, ah) = (w - 4, h - 4);
    s.fill(|r, c, color| {
        if r >= ah || c >= aw {
            return 0.0; // masked border
        }
        if r > ah * 3 / 4 {
            return 4.0 * c as f64 / aw as f64;
        }
        let patch = |i: u32| {
            c > aw * (2 * i + 1) / 8 && c < aw * (2 * i + 2) / 8 && r > ah / 4 && r < ah / 2
        };
        match color {
            Color::Red if patch(0) => 0.7,
            Color::Green if patch(1) => 0.7,
            Color::Blue if patch(2) => 0.7,
            _ if patch(0) || patch(1) || patch(2) => 0.05,
            _ => 0.18,
        }
    });
    let colour = s.to_bytes();
    std::fs::write(dir.join("synthetic_colour.dng"), &colour)?;

    for (name, mode, weights) in [
        ("merge4", Mode::Merge4, Weights::NONE),
        ("pixel", Mode::Pixel, Weights::NONE),
        ("merge4-red", Mode::Merge4, Weights::RED),
    ] {
        let out = convert(
            &colour,
            &Options {
                mode,
                weights,
                ..Options::default()
            },
        )?;
        let path = dir.join(format!("synthetic_mono-{name}.dng"));
        std::fs::write(&path, &out.dng)?;
        println!("{} ({}×{})", path.display(), out.width, out.height);
    }
    Ok(())
}
