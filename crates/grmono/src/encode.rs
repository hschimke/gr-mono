//! Writes a [`MonoImage`] as a linear, single-channel, 16-bit DNG.
//!
//! Metadata is carried over by allowlist only: anything describing the
//! colour mosaic or colour rendering (CFAPattern, AsShotNeutral,
//! ColorMatrix*, ForwardMatrix*, CameraCalibration*, ...) is never written.

use crate::opcodes::{self, Opcode};
use crate::tiff::{self, tag, ty, Entry, Ifd};
use crate::{CfaImage, Compression, Error, Mode, MonoImage, Warning, Weights};

/// Stored value of 0.0 (black). The headroom below it keeps noise under the
/// black level instead of clipping it.
pub const BLACK_OFFSET: u16 = 1024;
/// Stored value of 1.0 (white).
pub const WHITE: u16 = u16::MAX;

/// Identifies the output's rendering to editors. A distinct
/// UniqueCameraModel stops Lightroom applying the colour camera's profile.
const MODEL_SUFFIX: &str = " mono preview";

/// IFD0 tags copied from the input as they are.
const IFD0_ALLOWLIST: &[u16] = &[tag::MAKE, tag::MODEL, tag::ORIENTATION, tag::DATE_TIME];

/// EXIF tags copied from the input: exposure, lens and date.
const EXIF_ALLOWLIST: &[u16] = &[
    33434, // ExposureTime
    33437, // FNumber
    34850, // ExposureProgram
    34855, // PhotographicSensitivity (ISO)
    34864, // SensitivityType
    34865, // StandardOutputSensitivity
    34866, // RecommendedExposureIndex
    34867, // ISOSpeed
    36864, // ExifVersion
    36867, // DateTimeOriginal
    36868, // DateTimeDigitized
    36880, // OffsetTime
    36881, // OffsetTimeOriginal
    36882, // OffsetTimeDigitized
    37377, // ShutterSpeedValue
    37378, // ApertureValue
    37379, // BrightnessValue
    37380, // ExposureBiasValue
    37381, // MaxApertureValue
    37383, // MeteringMode
    37385, // Flash
    37386, // FocalLength
    37520, // SubSecTime
    37521, // SubSecTimeOriginal
    37522, // SubSecTimeDigitized
    41986, // ExposureMode
    41989, // FocalLengthIn35mmFilm
    42034, // LensSpecification
    42035, // LensMake
    42036, // LensModel
];

/// What the encoder needs from the input file.
#[derive(Clone, Debug, Default)]
pub(crate) struct SourceMeta {
    /// The input's IFD0, for the allowlisted tags.
    pub ifd0: Ifd,
    /// The IFD holding the raw image, for its opcode lists.
    pub raw: Ifd,
    /// The input's EXIF IFD.
    pub exif: Option<Ifd>,
    /// UniqueCameraModel, or Make + Model when it's missing.
    pub camera_model: String,
    pub baseline_exposure: f64,
    /// DefaultCrop origin and size as (x, y), relative to the active area.
    pub crop_origin: [f64; 2],
    pub crop_size: [f64; 2],
}

/// The stored codes of black (0.0) and white (1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Levels {
    pub black: u16,
    pub white: u16,
}

impl Levels {
    /// The finest 16 bits allow: [`BLACK_OFFSET`] to [`WHITE`].
    pub const FULL: Levels = Levels {
        black: BLACK_OFFSET,
        white: WHITE,
    };

    /// One code per input level, so the stored steps are as fine as the
    /// camera's own. Input levels are counted from the lowest black level
    /// to white, and multiplied by the ratio of the largest to the
    /// smallest non-zero filter weight: a weight below the others shrinks
    /// its channel's levels, and with them its noise, by that much. White
    /// balance gains and merge 4's shares only make steps coarser or
    /// average noise down by less than they shrink levels, so they need
    /// nothing. Never finer than [`Levels::FULL`]. The headroom under
    /// black keeps FULL's share of the range.
    pub fn sensor(cfa: &CfaImage, weights: Weights) -> Levels {
        let lowest_black = cfa.black.iter().copied().fold(f32::MAX, f32::min);
        let range = (cfa.white - lowest_black).max(1.0);
        let positive = [weights.r, weights.g, weights.b]
            .into_iter()
            .filter(|w| *w > 0.0);
        let (lo, hi) = positive.fold((f32::MAX, 0f32), |(lo, hi), w| (lo.min(w), hi.max(w)));
        let spread = if hi > 0.0 { hi / lo } else { 1.0 };
        let full = (WHITE - BLACK_OFFSET) as f32;
        let span = (range * spread).ceil().min(full);
        let black = (BLACK_OFFSET as f32 * span / full).round();
        Levels {
            black: black as u16,
            white: (black + span) as u16,
        }
    }

    /// Maps a linear value to its stored code.
    #[inline]
    pub fn quantise(self, v: f32) -> u16 {
        let span = (self.white - self.black) as f32;
        (self.black as f32 + v * span)
            .round()
            .clamp(0.0, self.white as f32) as u16
    }
}

/// Side of the square tiles lossless JPEG output is split into. A multiple
/// of 16, as TIFF requires, and the size Adobe's DNG Converter uses.
const TILE: usize = 256;

pub(crate) fn encode(
    img: &MonoImage,
    meta: &SourceMeta,
    mode: Mode,
    compression: Compression,
    levels: Levels,
) -> Result<(Vec<u8>, Vec<Warning>), Error> {
    let mut warnings = Vec::new();
    let mut ifd = Ifd::default();

    for &t in IFD0_ALLOWLIST {
        if let Some(e) = meta.ifd0.get(t) {
            ifd.set(t, e.clone());
        }
    }
    ifd.set(tag::NEW_SUBFILE_TYPE, Entry::longs(&[0]));
    ifd.set(tag::IMAGE_WIDTH, Entry::longs(&[img.width as u32]));
    ifd.set(tag::IMAGE_LENGTH, Entry::longs(&[img.height as u32]));
    ifd.set(tag::BITS_PER_SAMPLE, Entry::shorts(&[16]));
    let compression_code = match compression {
        Compression::None => 1,
        Compression::LosslessJpeg => 7,
    };
    ifd.set(tag::COMPRESSION, Entry::shorts(&[compression_code]));
    ifd.set(tag::PHOTOMETRIC, Entry::shorts(&[34892])); // LinearRaw
    ifd.set(tag::SAMPLES_PER_PIXEL, Entry::shorts(&[1]));
    ifd.set(tag::PLANAR_CONFIGURATION, Entry::shorts(&[1]));
    ifd.set(tag::SAMPLE_FORMAT, Entry::shorts(&[1]));
    ifd.set(
        tag::SOFTWARE,
        Entry::ascii(concat!("grmono ", env!("CARGO_PKG_VERSION"))),
    );
    if ifd.get(tag::ORIENTATION).is_none() {
        ifd.set(tag::ORIENTATION, Entry::shorts(&[1]));
    }
    ifd.set(tag::DNG_VERSION, Entry::bytes(&[1, 4, 0, 0]));
    ifd.set(
        tag::UNIQUE_CAMERA_MODEL,
        Entry::ascii(&format!("{}{MODEL_SUFFIX}", meta.camera_model)),
    );
    ifd.set(tag::BLACK_LEVEL, Entry::shorts(&[levels.black]));
    ifd.set(tag::WHITE_LEVEL, Entry::shorts(&[levels.white]));
    // Exposure is unchanged: white is still where a neutral's first channel
    // clips, as in the colour file. Adjust by adding to this, never by
    // overwriting it.
    ifd.set(
        tag::BASELINE_EXPOSURE,
        Entry::srationals(&[meta.baseline_exposure]),
    );

    let (origin, size) = crop_for(img, meta, mode);
    ifd.set(tag::DEFAULT_CROP_ORIGIN, Entry::longs(&origin));
    ifd.set(tag::DEFAULT_CROP_SIZE, Entry::longs(&size));

    if let Some(e) = meta.raw.get(tag::OPCODE_LIST_1) {
        let count = opcodes::parse_list(&e.data).map_or(0, |ops| ops.len());
        if count > 0 {
            warnings.push(Warning::OpcodeListSkipped { list: 1, count });
        }
    }
    // List 2's vignetting goes first, ahead of any warp, as in the colour
    // pipeline; then list 3's own opcodes.
    let mut kept = Vec::new();
    let lists = [
        (
            2,
            tag::OPCODE_LIST_2,
            opcodes::promote_list2 as fn(&[u8]) -> _,
        ),
        (3, tag::OPCODE_LIST_3, opcodes::rewrite_list3),
    ];
    for (list, t, pick) in lists {
        if let Some(e) = meta.raw.get(t) {
            match pick(&e.data) {
                Ok((ops, w)) => {
                    kept.extend(ops);
                    warnings.extend(w);
                }
                Err(_) => warnings.push(Warning::OpcodeListSkipped { list, count: 0 }),
            }
        }
    }
    let needs_1_3 = !kept.is_empty();
    if needs_1_3 {
        let raw: Vec<_> = kept.iter().map(Opcode::to_raw).collect();
        ifd.set(
            tag::OPCODE_LIST_3,
            Entry::undefined(opcodes::write_list(&raw)),
        );
    }
    // Readers older than this version may open the file; opcode lists need
    // at least 1.3.
    let backward = if needs_1_3 {
        [1, 3, 0, 0]
    } else {
        [1, 1, 0, 0]
    };
    ifd.set(tag::DNG_BACKWARD_VERSION, Entry::bytes(&backward));

    let exif = exif_ifd(meta);

    let codes: Vec<u16> = img.data.iter().map(|&v| levels.quantise(v)).collect();
    let dng = match compression {
        Compression::None => {
            let pixels: Vec<u8> = codes.iter().flat_map(|c| c.to_le_bytes()).collect();
            tiff::write_single_image(ifd, Some(exif), &pixels, img.height as u32, img.width * 2)
        }
        Compression::LosslessJpeg => {
            let tiles = ljpeg_tiles(&codes, img.width, img.height)?;
            tiff::write_tiled_image(ifd, Some(exif), &tiles, TILE as u32, TILE as u32)
        }
    };
    Ok((dng, warnings))
}

/// Copies one `TILE`×`TILE` tile out of the image. Tiles that overhang the
/// right or bottom edge repeat the edge pixels: readers ignore the padding,
/// and repeats cost almost nothing to compress.
#[cfg(any(feature = "rawler", test))]
fn tile_at(codes: &[u16], width: usize, height: usize, index: usize) -> Vec<u16> {
    let across = width.div_ceil(TILE);
    let (x0, y0) = ((index % across) * TILE, (index / across) * TILE);
    let mut tile = Vec::with_capacity(TILE * TILE);
    for y in 0..TILE {
        let row = &codes[(y0 + y).min(height - 1) * width..][..width];
        let x1 = (x0 + TILE).min(width);
        tile.extend_from_slice(&row[x0..x1]);
        tile.resize(tile.len() + (x0 + TILE - x1), row[width - 1]);
    }
    tile
}

/// Compresses one tile as a one-component, 16-bit lossless JPEG with the
/// given predictor (1–7, ITU T.81 table H.1).
#[cfg(feature = "rawler")]
fn ljpeg_tile(tile: &[u16], predictor: u8) -> Result<Vec<u8>, Error> {
    rawler::ljpeg92::LjpegCompressor::new(tile, TILE, TILE, 1, 16, predictor, 0, 0)
        .and_then(|c| c.encode())
        .map_err(|e| Error::Encode(format!("lossless JPEG: {e}")))
}

/// Splits the image into tiles and compresses each as a one-component,
/// 16-bit lossless JPEG. Each tile is encoded with all seven predictors and
/// keeps the smallest: the predictor is in every tile's own header, so
/// readers need nothing more. No single predictor wins on every camera and
/// mode, and the choice saves 2–11% over predictor 1 for about 0.1 s a file.
#[cfg(feature = "rawler")]
fn ljpeg_tiles(codes: &[u16], width: usize, height: usize) -> Result<Vec<Vec<u8>>, Error> {
    let count = width.div_ceil(TILE) * height.div_ceil(TILE);
    let one = |i: usize| -> Result<Vec<u8>, Error> {
        let tile = tile_at(codes, width, height, i);
        let mut best = ljpeg_tile(&tile, 1)?;
        for predictor in 2..=7 {
            let candidate = ljpeg_tile(&tile, predictor)?;
            if candidate.len() < best.len() {
                best = candidate;
            }
        }
        Ok(best)
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..count).into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    (0..count).map(one).collect()
}

/// [`Compression::validate`] refuses lossless JPEG without rawler, so this
/// is never reached.
#[cfg(not(feature = "rawler"))]
fn ljpeg_tiles(_: &[u16], _: usize, _: usize) -> Result<Vec<Vec<u8>>, Error> {
    Err(Error::InvalidOptions(
        "lossless JPEG output needs the `rawler` feature".into(),
    ))
}

/// Allowlisted EXIF tags. DNG lets EXIF tags sit in IFD0 too, so look there
/// when the EXIF IFD lacks one.
fn exif_ifd(meta: &SourceMeta) -> Ifd {
    let mut exif = Ifd::default();
    for &t in EXIF_ALLOWLIST {
        let found = meta
            .exif
            .as_ref()
            .and_then(|x| x.get(t))
            .or_else(|| meta.ifd0.get(t));
        if let Some(e) = found {
            exif.set(t, e.clone());
        }
    }
    if exif.get(36864).is_none() {
        exif.set(36864, Entry::new(ty::UNDEFINED, 4, b"0232".to_vec()));
    }
    exif
}

/// The default crop in output pixels. Merge 4 halves it, keeping only whole
/// output pixels inside the original crop.
fn crop_for(img: &MonoImage, meta: &SourceMeta, mode: Mode) -> ([u32; 2], [u32; 2]) {
    let dims = [img.width as f64, img.height as f64];
    let mut origin = [0u32; 2];
    let mut size = [0u32; 2];
    for i in 0..2 {
        // Non-finite values can't come from the decoder, but never let them
        // reach clamp(), which panics on NaN bounds.
        let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
        let (o0, s0) = (finite(meta.crop_origin[i]), finite(meta.crop_size[i]));
        let (mut o, mut e) = (o0, o0 + s0);
        if mode == Mode::Merge4 {
            o = (o / 2.0).ceil();
            e = (e / 2.0).floor();
        }
        let o = o.clamp(0.0, dims[i] - 1.0);
        let e = e.clamp(o + 1.0, dims[i]);
        origin[i] = o as u32;
        size[i] = (e - o) as u32;
    }
    (origin, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiff::Tiff;

    fn meta() -> SourceMeta {
        let mut ifd0 = Ifd::default();
        ifd0.set(tag::MAKE, Entry::ascii("RICOH IMAGING COMPANY, LTD."));
        ifd0.set(tag::MODEL, Entry::ascii("RICOH GR IV"));
        ifd0.set(tag::ORIENTATION, Entry::shorts(&[6]));
        ifd0.set(tag::AS_SHOT_NEUTRAL, Entry::rationals(&[0.5, 1.0, 0.6]));
        ifd0.set(50721, Entry::srationals(&[1.0; 9])); // ColorMatrix1
        ifd0.set(33434, Entry::rationals(&[0.01])); // ExposureTime in IFD0
        let mut raw = Ifd::default();
        raw.set(tag::CFA_PATTERN, Entry::bytes(&[0, 1, 1, 2]));
        let mut exif = Ifd::default();
        exif.set(42036, Entry::ascii("GR LENS 18.3mm F2.8"));
        exif.set(37500, Entry::undefined(vec![1, 2, 3, 4, 5])); // MakerNote
        SourceMeta {
            ifd0,
            raw,
            exif: Some(exif),
            camera_model: "RICOH GR IV".into(),
            baseline_exposure: -0.35,
            crop_origin: [3.0, 2.0],
            crop_size: [9.0, 6.0],
        }
    }

    fn image(w: usize, h: usize, v: f32) -> MonoImage {
        MonoImage {
            width: w,
            height: h,
            data: vec![v; w * h],
        }
    }

    fn parse(dng: &[u8]) -> Ifd {
        Tiff::parse(dng).unwrap().ifds.remove(0)
    }

    /// The stored codes of an output DNG, read back from strips or, for
    /// lossless JPEG, by decoding each tile with rawler's decoder.
    #[cfg(feature = "rawler")]
    fn stored_codes(dng: &[u8]) -> Vec<u16> {
        let ifd = parse(dng);
        let w = ifd.uint(tag::IMAGE_WIDTH).unwrap() as usize;
        let h = ifd.uint(tag::IMAGE_LENGTH).unwrap() as usize;
        match ifd.uint(tag::COMPRESSION) {
            Some(1) => {
                let off = ifd.uint(tag::STRIP_OFFSETS).unwrap() as usize;
                dng[off..off + w * h * 2]
                    .chunks(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect()
            }
            #[cfg(feature = "rawler")]
            Some(7) => {
                use rawler::decompressors::ljpeg::LjpegDecompressor;
                let tw = ifd.uint(tag::TILE_WIDTH).unwrap() as usize;
                let th = ifd.uint(tag::TILE_LENGTH).unwrap() as usize;
                let offs = ifd.get(tag::TILE_OFFSETS).unwrap().uints().unwrap();
                let lens = ifd.get(tag::TILE_BYTE_COUNTS).unwrap().uints().unwrap();
                let across = w.div_ceil(tw);
                assert_eq!(offs.len(), across * h.div_ceil(th));
                let mut out = vec![0u16; w * h];
                for (i, (o, l)) in offs.iter().zip(&lens).enumerate() {
                    let src = &dng[*o as usize..(o + l) as usize];
                    let mut tile = vec![0u16; tw * th];
                    LjpegDecompressor::new(src)
                        .unwrap()
                        .decode(&mut tile, 0, tw, tw, th, false)
                        .unwrap();
                    let (x0, y0) = ((i % across) * tw, (i / across) * th);
                    for y in y0..(y0 + th).min(h) {
                        for x in x0..(x0 + tw).min(w) {
                            out[y * w + x] = tile[(y - y0) * tw + (x - x0)];
                        }
                    }
                }
                out
            }
            c => panic!("unexpected compression {c:?}"),
        }
    }

    #[test]
    fn edge_tiles_repeat_the_last_row_and_column() {
        let (w, h) = (300, 260);
        let codes: Vec<u16> = (0..w * h).map(|i| i as u16).collect();
        let tile = tile_at(&codes, w, h, 3); // Second row, second column.
        assert_eq!(tile.len(), TILE * TILE);
        assert_eq!(tile[0], codes[TILE * w + TILE]);
        // Past the right edge: the last column, x = 299.
        assert_eq!(tile[50], codes[TILE * w + 299]);
        // Past the bottom edge: the last row, y = 259.
        assert_eq!(tile[10 * TILE], codes[259 * w + TILE]);
        assert_eq!(tile[TILE * TILE - 1], codes[259 * w + 299]);
    }

    /// Every stored code survives lossless JPEG exactly, including the
    /// extremes and jumps of 32768 or more that wrap in 16-bit prediction.
    #[cfg(feature = "rawler")]
    #[test]
    fn lossless_jpeg_round_trips_every_code() {
        // Not a multiple of the tile size, so edge tiles are padded.
        let (w, h) = (531, 300);
        let mut data = Vec::with_capacity(w * h);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for y in 0..h {
            for x in 0..w {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = match (y / 40) % 4 {
                    // Full-range noise.
                    0 => (seed % 65536) as f32 / 65535.0 * 1.05 - 0.02,
                    // Alternating black-most and white: diffs of ±65535.
                    1 => {
                        if x % 2 == 0 {
                            -1.0
                        } else {
                            1.0
                        }
                    }
                    // Jumps of exactly 32768 codes.
                    2 => {
                        if (x + y) % 2 == 0 {
                            -1.0
                        } else {
                            31744.0 / 64511.0
                        }
                    }
                    // A smooth ramp.
                    _ => x as f32 / w as f32,
                };
                data.push(v);
            }
        }
        let img = MonoImage {
            width: w,
            height: h,
            data,
        };
        let expected: Vec<u16> = img.data.iter().map(|&v| Levels::FULL.quantise(v)).collect();
        assert!(expected.contains(&0) && expected.contains(&WHITE));
        assert!(expected.contains(&32768));

        let (plain, _) =
            encode(&img, &meta(), Mode::Pixel, Compression::None, Levels::FULL).unwrap();
        let (lj, _) = encode(
            &img,
            &meta(),
            Mode::Pixel,
            Compression::LosslessJpeg,
            Levels::FULL,
        )
        .unwrap();
        let ifd = parse(&lj);
        assert_eq!(ifd.uint(tag::COMPRESSION), Some(7));
        assert_eq!(ifd.uint(tag::TILE_WIDTH), Some(TILE as u32));
        assert!(ifd.get(tag::STRIP_OFFSETS).is_none());
        assert_eq!(stored_codes(&plain), expected);
        assert_eq!(stored_codes(&lj), expected);
    }

    /// Each predictor decodes to the exact tile, including on full-range
    /// noise and ±32768 jumps where predictors 4–7 leave the 16-bit range.
    #[cfg(feature = "rawler")]
    #[test]
    fn every_predictor_round_trips_wrapping_data() {
        use rawler::decompressors::ljpeg::LjpegDecompressor;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let tile: Vec<u16> = (0..TILE * TILE)
            .map(|i| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let (x, y) = (i % TILE, i / TILE);
                match (y / 32) % 4 {
                    0 => seed as u16,
                    1 => [0, u16::MAX][(x + y) % 2],
                    2 => [0, 32768][(x / 2 + y) % 2],
                    _ => (x * 200 + y * 50) as u16,
                }
            })
            .collect();
        for predictor in 1..=7 {
            let enc = ljpeg_tile(&tile, predictor).unwrap();
            let mut out = vec![0u16; TILE * TILE];
            LjpegDecompressor::new(&enc)
                .unwrap()
                .decode(&mut out, 0, TILE, TILE, TILE, false)
                .unwrap();
            assert!(out == tile, "predictor {predictor} does not round-trip");
        }
    }

    /// A tile whose columns are each constant but jump from one column to
    /// the next compresses best from the row above, not from the left.
    #[cfg(feature = "rawler")]
    #[test]
    fn tiles_keep_the_smallest_predictor() {
        let codes: Vec<u16> = (0..TILE * TILE)
            .map(|i| ((i % TILE) * 97 % 4099) as u16 * 13)
            .collect();
        let chosen = &ljpeg_tiles(&codes, TILE, TILE).unwrap()[0];
        let left = ljpeg_tile(&codes, 1).unwrap();
        let smallest = (1..=7)
            .map(|p| ljpeg_tile(&codes, p).unwrap().len())
            .min()
            .unwrap();
        assert!(chosen.len() < left.len());
        assert_eq!(chosen.len(), smallest);
    }

    #[cfg(feature = "rawler")]
    #[test]
    fn lossless_jpeg_keeps_every_tag_of_the_plain_file() {
        let img = image(40, 30, 0.25);
        let (plain, _) =
            encode(&img, &meta(), Mode::Merge4, Compression::None, Levels::FULL).unwrap();
        let (lj, _) = encode(
            &img,
            &meta(),
            Mode::Merge4,
            Compression::LosslessJpeg,
            Levels::FULL,
        )
        .unwrap();
        let (mut a, mut b) = (parse(&plain), parse(&lj));
        assert_eq!(a.uint(tag::COMPRESSION), Some(1));
        let layout = [
            tag::COMPRESSION,
            tag::ROWS_PER_STRIP,
            tag::STRIP_OFFSETS,
            tag::STRIP_BYTE_COUNTS,
            tag::TILE_WIDTH,
            tag::TILE_LENGTH,
            tag::TILE_OFFSETS,
            tag::TILE_BYTE_COUNTS,
            tag::EXIF_IFD,
        ];
        for t in layout {
            a.entries.remove(&t);
            b.entries.remove(&t);
        }
        let strip = |ifd: &Ifd| -> Vec<_> {
            ifd.entries
                .iter()
                .map(|(t, e)| (*t, e.typ, e.count, e.data.clone()))
                .collect()
        };
        assert_eq!(strip(&a), strip(&b));
    }

    #[cfg(not(feature = "rawler"))]
    #[test]
    fn lossless_jpeg_is_refused_without_rawler() {
        assert!(matches!(
            Compression::LosslessJpeg.validate(),
            Err(Error::InvalidOptions(_))
        ));
    }

    #[test]
    fn sensor_levels_follow_the_input_range_and_filter() {
        use crate::synth::SynthDng;
        let dng = SynthDng::new(8, 8).to_bytes();
        let mut cfa = crate::decode_cfa(&dng).unwrap();
        cfa.black = vec![64.0, 64.0, 66.0, 64.0];
        cfa.white = 16317.0;
        // 16253 input levels: one code each, headroom scaled from 1024.
        let none = Levels::sensor(&cfa, Weights::NONE);
        assert_eq!(none.white - none.black, 16253);
        assert_eq!(none.black, (1024.0f32 * 16253.0 / 64511.0).round() as u16);
        // A green weight of 0.5 against red's 1 needs twice the codes.
        let half = Weights {
            r: 1.0,
            g: 0.5,
            b: 1.0,
        };
        assert_eq!(
            Levels::sensor(&cfa, half).white - Levels::sensor(&cfa, half).black,
            32506
        );
        // A zero weight is ignored; the red filter's spread of 50 hits the cap.
        let zero = Weights {
            r: 1.0,
            g: 0.0,
            b: 1.0,
        };
        assert_eq!(Levels::sensor(&cfa, zero), none);
        assert_eq!(Levels::sensor(&cfa, Weights::RED), Levels::FULL);
        // Values map linearly onto the new range, with headroom below black.
        assert_eq!(none.quantise(0.0), none.black);
        assert_eq!(none.quantise(1.0), none.white);
        assert_eq!(none.quantise(0.5), none.black + 8127);
        assert!(none.quantise(-0.001) < none.black);
    }

    #[test]
    fn quantises_with_headroom_below_black() {
        assert_eq!(Levels::FULL.quantise(0.0), BLACK_OFFSET);
        assert_eq!(Levels::FULL.quantise(1.0), WHITE);
        assert_eq!(Levels::FULL.quantise(0.999_999_9), WHITE);
        assert!(Levels::FULL.quantise(-0.001) < BLACK_OFFSET);
        assert_eq!(Levels::FULL.quantise(-1.0), 0);
    }

    #[test]
    fn writes_a_linear_raw_mono_dng() {
        let img = image(12, 8, 0.5);
        let (dng, warnings) =
            encode(&img, &meta(), Mode::Pixel, Compression::None, Levels::FULL).unwrap();
        assert!(warnings.is_empty());
        let ifd = parse(&dng);
        assert_eq!(ifd.uint(tag::PHOTOMETRIC), Some(34892));
        assert_eq!(ifd.uint(tag::SAMPLES_PER_PIXEL), Some(1));
        assert_eq!(ifd.uint(tag::BITS_PER_SAMPLE), Some(16));
        assert_eq!(ifd.uint(tag::BLACK_LEVEL), Some(BLACK_OFFSET as u32));
        assert_eq!(ifd.uint(tag::WHITE_LEVEL), Some(65535));
        assert_eq!(ifd.uint(tag::ORIENTATION), Some(6));
        assert_eq!(
            ifd.get(tag::UNIQUE_CAMERA_MODEL).unwrap().string().unwrap(),
            "RICOH GR IV mono preview"
        );
        let be = ifd.get(tag::BASELINE_EXPOSURE).unwrap().float(0).unwrap();
        assert!((be + 0.35).abs() < 1e-6);
        assert_eq!(
            ifd.get(tag::DEFAULT_CROP_ORIGIN).unwrap().uints(),
            Some(vec![3, 2])
        );
        assert_eq!(
            ifd.get(tag::DEFAULT_CROP_SIZE).unwrap().uints(),
            Some(vec![9, 6])
        );
        let off = ifd.uint(tag::STRIP_OFFSETS).unwrap() as usize;
        assert_eq!(
            u16::from_le_bytes([dng[off], dng[off + 1]]),
            Levels::FULL.quantise(0.5)
        );
    }

    #[test]
    fn never_carries_colour_tags_and_filters_exif() {
        let (dng, _) = encode(
            &image(4, 4, 0.0),
            &meta(),
            Mode::Merge4,
            Compression::None,
            Levels::FULL,
        )
        .unwrap();
        let ifd = parse(&dng);
        for t in [tag::CFA_PATTERN, tag::AS_SHOT_NEUTRAL, 50721] {
            assert!(ifd.get(t).is_none(), "tag {t} leaked");
        }
        let exif = ifd.exif.unwrap();
        assert!(exif.get(37500).is_none(), "MakerNote leaked");
        assert_eq!(
            exif.get(42036).unwrap().string().unwrap(),
            "GR LENS 18.3mm F2.8"
        );
        assert!(exif.get(33434).is_some(), "ExposureTime from IFD0 dropped");
        assert_eq!(exif.get(36864).unwrap().data, b"0232");
    }

    #[test]
    fn merge4_halves_the_crop_inside_the_original() {
        // Crop x: 3..12 → 1.5..6 → whole pixels 2..6. y: 2..8 → 1..4.
        let (dng, _) = encode(
            &image(6, 4, 0.0),
            &meta(),
            Mode::Merge4,
            Compression::None,
            Levels::FULL,
        )
        .unwrap();
        let ifd = parse(&dng);
        assert_eq!(
            ifd.get(tag::DEFAULT_CROP_ORIGIN).unwrap().uints(),
            Some(vec![2, 1])
        );
        assert_eq!(
            ifd.get(tag::DEFAULT_CROP_SIZE).unwrap().uints(),
            Some(vec![4, 3])
        );
    }

    #[test]
    fn hostile_crops_do_not_panic() {
        for (o, sz) in [
            ([f64::NAN, 1.0], [f64::INFINITY, 2.0]),
            ([1e12, -5.0], [-1e12, 0.0]),
            ([5.0, 3.0], [0.0, 0.0]),
        ] {
            let mut m = meta();
            m.crop_origin = o;
            m.crop_size = sz;
            for mode in [Mode::Merge4, Mode::Pixel] {
                let (dng, _) =
                    encode(&image(6, 4, 0.0), &m, mode, Compression::None, Levels::FULL).unwrap();
                let ifd = parse(&dng);
                let size = ifd.get(tag::DEFAULT_CROP_SIZE).unwrap().uints().unwrap();
                assert!(size[0] >= 1 && size[1] >= 1);
            }
        }
    }

    fn vignette(k0: f64) -> crate::opcodes::RawOpcode {
        crate::opcodes::RawOpcode {
            id: crate::opcodes::id::FIX_VIGNETTE_RADIAL,
            version: [1, 3, 0, 0],
            flags: 0,
            params: [k0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect(),
        }
    }

    fn gain_map() -> crate::opcodes::RawOpcode {
        crate::opcodes::RawOpcode {
            id: crate::opcodes::id::GAIN_MAP,
            version: [1, 3, 0, 0],
            flags: 0,
            params: vec![],
        }
    }

    #[test]
    fn rewrites_opcode_list_3_drops_list_1_and_promotes_list_2_vignetting() {
        use crate::opcodes::{id, write_list};
        let mut m = meta();
        m.raw.set(
            tag::OPCODE_LIST_1,
            Entry::undefined(write_list(&[gain_map()])),
        );
        m.raw.set(
            tag::OPCODE_LIST_2,
            Entry::undefined(write_list(&[vignette(0.2), gain_map()])),
        );
        m.raw.set(
            tag::OPCODE_LIST_3,
            Entry::undefined(write_list(&[vignette(0.1), gain_map()])),
        );
        let (dng, warnings) = encode(
            &image(4, 4, 0.0),
            &m,
            Mode::Pixel,
            Compression::None,
            Levels::FULL,
        )
        .unwrap();
        let ifd = parse(&dng);
        assert_eq!(
            ifd.get(tag::OPCODE_LIST_3).unwrap().data,
            write_list(&[vignette(0.2), vignette(0.1)])
        );
        assert!(ifd.get(tag::OPCODE_LIST_1).is_none());
        assert!(ifd.get(tag::OPCODE_LIST_2).is_none());
        assert_eq!(
            ifd.get(tag::DNG_BACKWARD_VERSION).unwrap().data,
            vec![1, 3, 0, 0]
        );
        let gm = |list| Warning::OpcodeSkipped {
            list,
            id: id::GAIN_MAP,
            name: "GainMap",
        };
        assert_eq!(
            warnings,
            vec![
                Warning::OpcodeListSkipped { list: 1, count: 1 },
                gm(2),
                gm(3)
            ]
        );
    }

    /// FixVignetteRadial in list 2 goes to the front of list 3, ahead of the
    /// warp, as in the colour pipeline. This is what X100S DNGs carry.
    #[test]
    fn promotes_vignette_from_list_2_ahead_of_list_3() {
        use crate::opcodes::{write_list, Opcode, RawOpcode};
        let green = [1.0, 0.02, 0.0, 0.0, 0.0, 0.0];
        let warp = |planes: &[[f64; 6]]| {
            let mut p = (planes.len() as u32).to_be_bytes().to_vec();
            for c in planes.iter().flatten().chain(&[0.5, 0.5]) {
                p.extend(c.to_be_bytes());
            }
            RawOpcode {
                id: crate::opcodes::id::WARP_RECTILINEAR,
                version: [1, 3, 0, 0],
                flags: 1,
                params: p,
            }
        };
        let mut m = meta();
        m.raw.set(
            tag::OPCODE_LIST_2,
            Entry::undefined(write_list(&[vignette(0.1)])),
        );
        m.raw.set(
            tag::OPCODE_LIST_3,
            Entry::undefined(write_list(&[warp(&[[1.0; 6], green, [0.5; 6]])])),
        );
        let (dng, warnings) = encode(
            &image(4, 4, 0.0),
            &m,
            Mode::Merge4,
            Compression::None,
            Levels::FULL,
        )
        .unwrap();
        let ifd = parse(&dng);
        let kept: Vec<_> = crate::opcodes::parse_list(&ifd.get(tag::OPCODE_LIST_3).unwrap().data)
            .unwrap()
            .iter()
            .map(|r| Opcode::parse(r).unwrap().to_raw())
            .collect();
        assert_eq!(kept, vec![vignette(0.1), warp(&[green])]);
        assert!(ifd.get(tag::OPCODE_LIST_2).is_none());
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}
