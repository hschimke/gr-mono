//! End-to-end: synthetic colour DNG bytes in, mono DNG bytes out.

use grmono::opcodes::{id, RawOpcode};
use grmono::synth::SynthDng;
use grmono::tiff::{tag, Ifd, Tiff};
use grmono::{convert, CfaPattern, Color, Error, Mode, Options, Warning, Weights};

const BLACK: f64 = 1024.0;
const SPAN: f64 = 65535.0 - 1024.0;

fn opts(mode: Mode) -> Options {
    Options {
        mode,
        ..Options::default()
    }
}

/// The output's IFD0 and its pixels as linear values (0 black, 1 white).
fn read(dng: &[u8]) -> (Ifd, Vec<f64>) {
    let ifd = Tiff::parse(dng).unwrap().ifds.remove(0);
    let w = ifd.uint(tag::IMAGE_WIDTH).unwrap() as usize;
    let h = ifd.uint(tag::IMAGE_LENGTH).unwrap() as usize;
    let offs = ifd.get(tag::STRIP_OFFSETS).unwrap().uints().unwrap();
    let lens = ifd.get(tag::STRIP_BYTE_COUNTS).unwrap().uints().unwrap();
    let mut px = Vec::with_capacity(w * h);
    for (o, l) in offs.iter().zip(lens) {
        for &b in dng[*o as usize..(*o + l) as usize].as_chunks::<2>().0 {
            px.push((u16::from_le_bytes(b) as f64 - BLACK) / SPAN);
        }
    }
    assert_eq!(px.len(), w * h);
    (ifd, px)
}

fn assert_flat(px: &[f64], v: f64, tol: f64) {
    for (i, p) in px.iter().enumerate() {
        assert!((p - v).abs() <= tol, "pixel {i}: {p} != {v}");
    }
}

#[test]
fn flat_grey_is_flat_in_every_mode() {
    let dng = SynthDng::new(24, 20).fill(|_, _, _| 0.18).to_bytes();

    let out = convert(&dng, &opts(Mode::Merge4)).unwrap();
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    // Active area is 20×16; merge 4 halves it.
    assert_eq!((out.width, out.height), (10, 8));
    let (ifd, px) = read(&out.dng);
    assert_eq!(ifd.uint(tag::PHOTOMETRIC), Some(34892));
    assert_eq!(ifd.uint(tag::SAMPLES_PER_PIXEL), Some(1));
    assert_flat(&px, 0.18, 5e-4);

    for mode in [
        Mode::Pixel,
        Mode::PixelLocal,
        Mode::PixelEdge,
        Mode::PixelMdl,
        Mode::PixelPhoton,
        Mode::PixelHdr,
    ] {
        let out = convert(&dng, &opts(mode)).unwrap();
        assert_eq!((out.width, out.height), (20, 16), "{mode:?}");
        let (ifd, px) = read(&out.dng);
        // Full-size modes keep the whole frame as their crop, unhalved.
        assert_eq!(
            ifd.get(tag::DEFAULT_CROP_SIZE).and_then(|e| e.floats()),
            Some(vec![20.0, 16.0]),
            "{mode:?}"
        );
        assert_flat(&px, 0.18, 5e-4);
    }
}

/// Odd ActiveArea offsets: CFAPattern and BlackLevel are both counted from
/// the ActiveArea corner, so colours must stay in place.
#[test]
fn odd_active_area_offset_keeps_colours_in_place() {
    for (top, left) in [(1, 1), (1, 2), (2, 1), (3, 5)] {
        let mut s = SynthDng::new(21, 19);
        s.active_area = [top, left, 19 - 1, 21 - 1];
        s.black = [[400, 600], [500, 700]];
        s.neutral = [1.0, 1.0, 1.0];
        // Red sites bright, everything else dark.
        s.fill(|_, _, c| if c == Color::Red { 0.8 } else { 0.1 });
        let out = convert(&s.to_bytes(), &opts(Mode::Pixel)).unwrap();
        let (_, px) = read(&out.dng);
        let w = out.width as usize;
        for (i, v) in px.iter().enumerate() {
            let (r, c) = (i / w, i % w);
            let expected = if (r % 2, c % 2) == (0, 0) { 0.8 } else { 0.1 };
            assert!(
                (v - expected).abs() < 1e-3,
                "offset ({top},{left}) pixel ({r},{c}) = {v}, expected {expected}"
            );
        }
    }
}

#[test]
fn every_bayer_phase_is_read_from_cfa_pattern() {
    use Color::*;
    for pattern in [
        [[Red, Green], [Green, Blue]],
        [[Green, Red], [Blue, Green]],
        [[Blue, Green], [Green, Red]],
        [[Green, Blue], [Red, Green]],
    ] {
        let mut s = SynthDng::new(12, 12);
        s.pattern = CfaPattern::bayer(pattern);
        s.neutral = [1.0, 1.0, 1.0];
        s.fill(|_, _, c| if c == Blue { 0.9 } else { 0.0 });
        let out = convert(&s.to_bytes(), &opts(Mode::Pixel)).unwrap();
        let (_, px) = read(&out.dng);
        let w = out.width as usize;
        for (i, v) in px.iter().enumerate() {
            let blue = pattern[(i / w) % 2][(i % w) % 2] == Blue;
            assert!((v - if blue { 0.9 } else { 0.0 }).abs() < 1e-3);
        }
    }
}

#[test]
fn below_black_noise_survives_the_write() {
    let mut s = SynthDng::new(12, 12);
    s.fill(|_, _, _| 0.0);
    s.raw.iter_mut().for_each(|v| *v -= 30);
    for mode in [Mode::Merge4, Mode::Pixel] {
        let (_, px) = read(&convert(&s.to_bytes(), &opts(mode)).unwrap().dng);
        assert!(px.iter().all(|&v| v < 0.0), "{mode:?}");
    }
}

#[test]
fn blown_neutral_highlights_are_uniform_white_in_pixel_mode() {
    let dng = SynthDng::new(16, 16).fill(|_, _, _| 3.0).to_bytes();
    let (_, px) = read(&convert(&dng, &opts(Mode::Pixel)).unwrap().dng);
    assert_flat(&px, 1.0, 0.0);
}

#[test]
fn neutral_at_first_clip_is_exactly_white_in_merge4() {
    let dng = SynthDng::new(16, 16).fill(|_, _, _| 1.0).to_bytes();
    let (_, px) = read(&convert(&dng, &opts(Mode::Merge4)).unwrap().dng);
    assert_flat(&px, 1.0, 0.0);
}

#[test]
fn linearization_table_is_applied_before_black_and_white() {
    let mut s = SynthDng::new(12, 12);
    s.neutral = [1.0, 1.0, 1.0];
    s.black = [[0; 2]; 2];
    s.white = 4000;
    // Codes 0..=255 map to 0, 16, 32, ... 4080.
    s.linearization = Some((0..256).map(|i| i * 16).collect());
    s.raw.iter_mut().for_each(|v| *v = 125); // → 2000, half of white.
    let (_, px) = read(&convert(&s.to_bytes(), &opts(Mode::Pixel)).unwrap().dng);
    assert_flat(&px, 0.5, 1e-4);
}

#[test]
fn packed_bit_depths_decode() {
    let mut s = SynthDng::new(13, 10);
    s.bits = 14;
    s.fill(|r, c, _| 0.1 + 0.01 * ((r ^ c) % 7) as f64);
    let packed = convert(&s.to_bytes(), &opts(Mode::Pixel)).unwrap();
    s.bits = 16;
    let plain = convert(&s.to_bytes(), &opts(Mode::Pixel)).unwrap();
    assert_eq!(read(&packed.dng).1, read(&plain.dng).1);
}

#[test]
fn metadata_crop_and_opcodes_carry_over() {
    let mut s = SynthDng::new(40, 30);
    s.orientation = 8;
    s.crop = Some(([3, 2], [30, 22]));
    let vignette = RawOpcode {
        id: id::FIX_VIGNETTE_RADIAL,
        version: [1, 3, 0, 0],
        flags: 0,
        params: [0.2f64, 0.1, 0.0, 0.0, 0.0, 0.5, 0.5]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect(),
    };
    let gain_map = RawOpcode {
        id: id::GAIN_MAP,
        version: [1, 3, 0, 0],
        flags: 1,
        params: vec![0; 8],
    };
    s.opcode_list3 = vec![vignette, gain_map.clone()];
    s.opcode_list2 = vec![gain_map];
    s.fill(|_, _, _| 0.3);

    let out = convert(&s.to_bytes(), &opts(Mode::Merge4)).unwrap();
    assert_eq!(
        out.warnings,
        vec![
            Warning::OpcodeSkipped {
                list: 2,
                id: id::GAIN_MAP,
                name: "GainMap"
            },
            Warning::OpcodeSkipped {
                list: 3,
                id: id::GAIN_MAP,
                name: "GainMap"
            },
        ]
    );
    let (ifd, _) = read(&out.dng);
    assert_eq!(ifd.uint(tag::ORIENTATION), Some(8));
    assert!(ifd.get(tag::OPCODE_LIST_3).is_some());
    assert!(ifd.get(tag::CFA_PATTERN).is_none());
    assert!(ifd.get(tag::AS_SHOT_NEUTRAL).is_none());
    assert!(ifd.get(50721).is_none(), "ColorMatrix1 leaked");
    assert!(ifd.get(50778).is_none(), "CalibrationIlluminant1 leaked");
    let be = ifd.get(tag::BASELINE_EXPOSURE).unwrap().float(0).unwrap();
    assert!((be + 0.35).abs() < 1e-6);
    // Crop x 3..33 → 2..16, y 2..24 → 1..12.
    assert_eq!(
        ifd.get(tag::DEFAULT_CROP_ORIGIN).unwrap().uints(),
        Some(vec![2, 1])
    );
    assert_eq!(
        ifd.get(tag::DEFAULT_CROP_SIZE).unwrap().uints(),
        Some(vec![14, 11])
    );
    let exif = ifd.exif.as_ref().unwrap();
    assert!(exif.get(33434).is_some(), "ExposureTime");
    assert!(exif.get(42036).is_some(), "LensModel");
    assert!(exif.get(37500).is_none(), "MakerNote leaked");
}

#[cfg(feature = "rawler")]
#[test]
fn lossless_jpeg_output_is_tiled_and_recognised_as_monochrome() {
    use grmono::Compression;
    let dng = SynthDng::new(24, 20).fill(|_, _, _| 0.18).to_bytes();
    for mode in [Mode::Merge4, Mode::Pixel, Mode::PixelLocal, Mode::PixelEdge] {
        let opts = Options {
            mode,
            compression: Compression::LosslessJpeg,
            ..Options::default()
        };
        let out = convert(&dng, &opts).unwrap();
        let plain = convert(&dng, &self::opts(mode)).unwrap();
        assert_eq!((out.width, out.height), (plain.width, plain.height));
        let ifd = Tiff::parse(&out.dng).unwrap().ifds.remove(0);
        assert_eq!(ifd.uint(tag::COMPRESSION), Some(7), "{mode:?}");
        assert_eq!(ifd.uint(tag::TILE_WIDTH), Some(256));
        assert_eq!(ifd.get(tag::TILE_OFFSETS).unwrap().count, 1);
        assert!(matches!(
            convert(&out.dng, &opts),
            Err(Error::AlreadyMonochrome)
        ));
    }
}

#[test]
fn own_output_is_recognised_as_monochrome() {
    let dng = SynthDng::new(12, 12).fill(|_, _, _| 0.5).to_bytes();
    let out = convert(&dng, &opts(Mode::Merge4)).unwrap();
    assert!(matches!(
        convert(&out.dng, &opts(Mode::Merge4)),
        Err(Error::AlreadyMonochrome)
    ));
}

/// Sensor precision stores one code per input level, keeping values to
/// within rounding of full precision's.
#[test]
fn sensor_precision_stores_one_code_per_input_level() {
    use grmono::Precision;
    let dng = SynthDng::new(24, 20)
        .fill(|x, y, _| 0.02 + 0.04 * (x + y) as f64)
        .to_bytes();
    for mode in [Mode::Merge4, Mode::Pixel, Mode::PixelLocal] {
        let full = convert(&dng, &opts(mode)).unwrap();
        let sensor = convert(
            &dng,
            &Options {
                mode,
                precision: Precision::Sensor,
                ..Options::default()
            },
        )
        .unwrap();
        let (fi, fpx) = read(&full.dng);
        let si = Tiff::parse(&sensor.dng).unwrap().ifds.remove(0);
        let (black, white) = (
            si.uint(tag::BLACK_LEVEL).unwrap() as f64,
            si.uint(tag::WHITE_LEVEL).unwrap() as f64,
        );
        assert_eq!(fi.uint(tag::WHITE_LEVEL), Some(65535));
        let synth = SynthDng::new(1, 1);
        let lowest_black = synth.black.iter().flatten().copied().min().unwrap();
        let levels = (synth.white - lowest_black) as f64;
        assert_eq!(white - black, levels, "{mode:?}");
        let offs = si.get(tag::STRIP_OFFSETS).unwrap().uints().unwrap();
        let px: Vec<f64> = sensor.dng[offs[0] as usize..]
            .as_chunks::<2>()
            .0
            .iter()
            .take(fpx.len())
            .map(|b| (u16::from_le_bytes(*b) as f64 - black) / (white - black))
            .collect();
        for (f, s) in fpx.iter().zip(&px) {
            // Half a sensor step, plus full precision's own half step.
            assert!(
                (f - s).abs() <= 0.5 / levels + 0.5 / SPAN + 1e-9,
                "{mode:?}: {f} vs {s}"
            );
        }
    }
}

#[test]
fn rejects_non_dngs_and_bad_weights() {
    assert!(matches!(
        convert(b"not a tiff", &Options::default()),
        Err(Error::NotTiff)
    ));
    let dng = SynthDng::new(12, 12).to_bytes();
    let bad = Options {
        weights: Weights {
            r: -1.0,
            g: 1.0,
            b: 1.0,
        },
        ..Options::default()
    };
    assert!(matches!(convert(&dng, &bad), Err(Error::InvalidOptions(_))));
    // Truncated file: header fine, data gone.
    assert!(convert(&dng[..dng.len() / 2], &Options::default()).is_err());
}

#[test]
fn decode_cfa_matches_synthetic_dimensions() {
    let mut s = SynthDng::new(20, 16);
    s.pattern = CfaPattern::bayer([[Color::Green, Color::Red], [Color::Blue, Color::Green]]);
    s.fill(|_, _, _| 0.25);
    let cfa = grmono::decode_cfa(&s.to_bytes()).unwrap();
    assert_eq!((cfa.width, cfa.height), (16, 12));
    assert_eq!(cfa.pattern, s.pattern);
    assert_eq!(cfa.samples.len(), 16 * 12);
}

/// 64-bit FNV-1a: a stable digest of output bytes for the test below.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Characterisation: Bayer output must stay byte-identical while the CFA
/// handling is generalised. These digests were recorded at `ae141e9`.
#[test]
fn bayer_outputs_are_unchanged() {
    type Scene = fn(u32, u32, Color) -> f64;
    let scenes: [Scene; 3] = [
        |r, c, col| {
            (0.05 + 0.9 * ((r as f64 + c as f64) / 76.0).min(1.0)) * [1.0, 0.6, 0.3][col.index()]
        },
        |_, c, col| {
            if c < 20 {
                [0.7, 0.12, 0.05][col.index()]
            } else {
                0.3
            }
        },
        |r, c, _| {
            if r < 6 {
                1.4
            } else {
                0.02 + 0.01 * (c % 7) as f64
            }
        },
    ];
    let mut digests = Vec::new();
    for odd in [false, true] {
        for scene in scenes {
            let mut s = SynthDng::new(40, 36);
            if odd {
                s.active_area = [3, 1, 33, 39];
            }
            s.fill(scene);
            let dng = s.to_bytes();
            for mode in [Mode::Merge4, Mode::Pixel, Mode::PixelLocal] {
                for weights in [Weights::NONE, Weights::RED] {
                    let o = Options {
                        mode,
                        weights,
                        ..Options::default()
                    };
                    digests.push(fnv1a(&convert(&dng, &o).unwrap().dng));
                }
            }
        }
    }
    const EXPECTED: [u64; 36] = [
        16789516968009130396,
        15029004833787522141,
        4320380404957249493,
        3269420468371354188,
        6083817981458087608,
        1959683060198327419,
        3040377445276849001,
        5773179740294160745,
        9676020751900528876,
        822775019187741484,
        17328079594467877156,
        5928968516530638060,
        364624002303593329,
        16007068561489233465,
        16948585163547394083,
        1031342747741026567,
        12253955690725927211,
        7229403341377254918,
        7410647375929017768,
        5477863004698466750,
        1791501282852746385,
        18083422177680632742,
        3401465485694445573,
        3006679871922951793,
        2735932149890527159,
        15451038050789365777,
        13559011868649863660,
        4384515468624166341,
        13523965420862241808,
        9173788658396155989,
        81809762287722886,
        14028336621572073950,
        7084039991406194845,
        1211900883258462072,
        17941713396395801745,
        11554684447897871949,
    ];
    assert_eq!(digests, EXPECTED, "digests: {digests:?}");
}

#[test]
fn xtrans_flat_grey_is_flat_in_pixel_mode() {
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, _| 0.18).to_bytes();
    let out = convert(&dng, &opts(Mode::Pixel)).unwrap();
    assert_eq!((out.width, out.height), (38, 36));
    assert_flat(&read(&out.dng).1, 0.18, 5e-4);
}

/// CFAPattern is counted from the ActiveArea corner for X-Trans too, even
/// when the offset isn't a multiple of the 6×6 repeat.
#[test]
fn xtrans_phase_is_read_from_the_active_area_corner() {
    let mut s = SynthDng::xtrans(44, 41);
    s.active_area = [1, 4, 41, 44];
    s.fill(|_, _, c| if c == Color::Red { 0.5 } else { 0.0 });
    let o = Options {
        mode: Mode::Pixel,
        weights: Weights {
            r: 1.0,
            g: 0.0,
            b: 0.0,
        },
        ..Options::default()
    };
    let out = convert(&s.to_bytes(), &o).unwrap();
    assert_eq!((out.width, out.height), (40, 40));
    let px = read(&out.dng).1;
    for r in 0..40 {
        for c in 0..40 {
            let red = s.color_at(r as u32 + 1, c as u32 + 4) == Color::Red;
            assert_eq!(px[r * 40 + c] > 0.1, red, "({r},{c})");
        }
    }
}

#[test]
fn merge4_refuses_xtrans_and_names_the_fix() {
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, _| 0.18).to_bytes();
    let err = convert(&dng, &opts(Mode::Merge4)).unwrap_err().to_string();
    assert!(
        err.contains("X-Trans") && err.contains("pixel-local"),
        "{err}"
    );
}

#[test]
fn pixel_edge_and_experimental_modes_refuse_xtrans_and_name_the_fix() {
    let dng = SynthDng::xtrans(42, 40).fill(|_, _, _| 0.18).to_bytes();
    for mode in [
        Mode::PixelEdge,
        Mode::PixelMdl,
        Mode::PixelPhoton,
        Mode::PixelHdr,
    ] {
        let err = convert(&dng, &opts(mode)).unwrap_err().to_string();
        assert!(
            err.contains("X-Trans") && err.contains("pixel-local"),
            "{mode:?}: {err}"
        );
    }
}

#[test]
fn xtrans_pixel_local_has_no_grid_on_flat_colour() {
    // A saturated orange: pixel mode shows the pattern, pixel-local doesn't.
    let dng = SynthDng::xtrans(42, 40)
        .fill(|_, _, c| [0.6, 0.25, 0.05][c.index()])
        .to_bytes();
    let px = read(&convert(&dng, &opts(Mode::PixelLocal)).unwrap().dng).1;
    let mean = px.iter().sum::<f64>() / px.len() as f64;
    assert_flat(&px, mean, 2e-3);
    let grid = read(&convert(&dng, &opts(Mode::Pixel)).unwrap().dng).1;
    assert!(grid.iter().any(|p| (p - mean).abs() > 0.05));
}

#[test]
fn xtrans_pixel_local_reaches_partial_cells_at_every_edge() {
    // 37×35 active area: partial cells on the right and bottom, and a
    // 1-column strip left of the cell origin.
    let dng = SynthDng::xtrans(41, 39).fill(|_, _, _| 0.18).to_bytes();
    let out = convert(&dng, &opts(Mode::PixelLocal)).unwrap();
    assert_eq!((out.width, out.height), (37, 35));
    assert_flat(&read(&out.dng).1, 0.18, 5e-4);
}

/// Pixel-local reads a steep slope across a cell as colour, so on a
/// neutral gradient it drifts from pixel mode. X-Trans must drift no more
/// than Bayer already does, and both must stay close on a gentle one.
#[test]
fn xtrans_pixel_local_tracks_pixel_on_neutral_gradients_like_bayer() {
    let worst = |xtrans: bool, slope: f64| {
        let mut s = if xtrans {
            SynthDng::xtrans(44, 42)
        } else {
            SynthDng::new(44, 42)
        };
        s.fill(|r, c, _| 0.2 + slope * (r as f64 + c as f64).min(80.0));
        let dng = s.to_bytes();
        let local = read(&convert(&dng, &opts(Mode::PixelLocal)).unwrap().dng).1;
        let pixel = read(&convert(&dng, &opts(Mode::Pixel)).unwrap().dng).1;
        local
            .iter()
            .zip(&pixel)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    for slope in [0.001, 0.008] {
        let (x, b) = (worst(true, slope), worst(false, slope));
        assert!(x <= b + 1e-4, "slope {slope}: X-Trans {x} vs Bayer {b}");
    }
    assert!(worst(true, 0.001) < 1e-3);
}
