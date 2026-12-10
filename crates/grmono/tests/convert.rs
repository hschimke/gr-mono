//! End-to-end: synthetic colour DNG bytes in, mono DNG bytes out.

use grmono::opcodes::{id, RawOpcode};
use grmono::synth::SynthDng;
use grmono::tiff::{tag, Ifd, Tiff};
use grmono::{convert, Color, Error, Mode, Options, Warning, Weights};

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

    for mode in [Mode::Pixel, Mode::PixelLocal, Mode::PixelEdge] {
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
        s.pattern = pattern;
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
            Warning::OpcodeListSkipped { list: 2, count: 1 },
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
    s.pattern = [[Color::Green, Color::Red], [Color::Blue, Color::Green]];
    s.fill(|_, _, _| 0.25);
    let cfa = grmono::decode_cfa(&s.to_bytes()).unwrap();
    assert_eq!((cfa.width, cfa.height), (16, 12));
    assert_eq!(cfa.pattern, s.pattern);
    assert_eq!(cfa.samples.len(), 16 * 12);
}
