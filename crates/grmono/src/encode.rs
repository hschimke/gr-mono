//! Writes a [`MonoImage`] as a linear, single-channel, 16-bit DNG.
//!
//! Metadata is carried over by allowlist only: anything describing the
//! colour mosaic or colour rendering (CFAPattern, AsShotNeutral,
//! ColorMatrix*, ForwardMatrix*, CameraCalibration*, ...) is never written.

use crate::opcodes::{self, Opcode};
use crate::tiff::{self, tag, ty, Entry, Ifd};
use crate::{Mode, MonoImage, Warning};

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

/// Maps a linear value to its stored 16-bit code.
#[inline]
pub fn quantise(v: f32) -> u16 {
    let span = (WHITE - BLACK_OFFSET) as f32;
    (BLACK_OFFSET as f32 + v * span)
        .round()
        .clamp(0.0, WHITE as f32) as u16
}

pub(crate) fn encode(img: &MonoImage, meta: &SourceMeta, mode: Mode) -> (Vec<u8>, Vec<Warning>) {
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
    ifd.set(tag::COMPRESSION, Entry::shorts(&[1]));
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
    ifd.set(tag::BLACK_LEVEL, Entry::shorts(&[BLACK_OFFSET]));
    ifd.set(tag::WHITE_LEVEL, Entry::shorts(&[WHITE]));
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

    for (list, t) in [(1, tag::OPCODE_LIST_1), (2, tag::OPCODE_LIST_2)] {
        if let Some(e) = meta.raw.get(t) {
            let count = opcodes::parse_list(&e.data).map_or(0, |ops| ops.len());
            if count > 0 {
                warnings.push(Warning::OpcodeListSkipped { list, count });
            }
        }
    }
    let mut needs_1_3 = false;
    if let Some(e) = meta.raw.get(tag::OPCODE_LIST_3) {
        match opcodes::rewrite_list3(&e.data) {
            Ok((kept, w)) => {
                warnings.extend(w);
                if !kept.is_empty() {
                    let raw: Vec<_> = kept.iter().map(Opcode::to_raw).collect();
                    ifd.set(
                        tag::OPCODE_LIST_3,
                        Entry::undefined(opcodes::write_list(&raw)),
                    );
                    needs_1_3 = true;
                }
            }
            Err(_) => warnings.push(Warning::OpcodeListSkipped { list: 3, count: 0 }),
        }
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

    let mut pixels = Vec::with_capacity(img.data.len() * 2);
    for &v in &img.data {
        pixels.extend_from_slice(&quantise(v).to_le_bytes());
    }
    let dng = tiff::write_single_image(ifd, Some(exif), &pixels, img.height as u32, img.width * 2);
    (dng, warnings)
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

    #[test]
    fn quantises_with_headroom_below_black() {
        assert_eq!(quantise(0.0), BLACK_OFFSET);
        assert_eq!(quantise(1.0), WHITE);
        assert_eq!(quantise(0.999_999_9), WHITE);
        assert!(quantise(-0.001) < BLACK_OFFSET);
        assert_eq!(quantise(-1.0), 0);
    }

    #[test]
    fn writes_a_linear_raw_mono_dng() {
        let img = image(12, 8, 0.5);
        let (dng, warnings) = encode(&img, &meta(), Mode::Pixel);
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
        assert_eq!(u16::from_le_bytes([dng[off], dng[off + 1]]), quantise(0.5));
    }

    #[test]
    fn never_carries_colour_tags_and_filters_exif() {
        let (dng, _) = encode(&image(4, 4, 0.0), &meta(), Mode::Merge4);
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
        let (dng, _) = encode(&image(6, 4, 0.0), &meta(), Mode::Merge4);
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
                let (dng, _) = encode(&image(6, 4, 0.0), &m, mode);
                let ifd = parse(&dng);
                let size = ifd.get(tag::DEFAULT_CROP_SIZE).unwrap().uints().unwrap();
                assert!(size[0] >= 1 && size[1] >= 1);
            }
        }
    }

    #[test]
    fn rewrites_opcode_list_3_and_drops_lists_1_and_2() {
        use crate::opcodes::{id, write_list, RawOpcode};
        let vignette = RawOpcode {
            id: id::FIX_VIGNETTE_RADIAL,
            version: [1, 3, 0, 0],
            flags: 0,
            params: [0.1f64, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect(),
        };
        let gain_map = RawOpcode {
            id: id::GAIN_MAP,
            version: [1, 3, 0, 0],
            flags: 0,
            params: vec![],
        };
        let mut m = meta();
        m.raw.set(
            tag::OPCODE_LIST_3,
            Entry::undefined(write_list(&[vignette.clone(), gain_map.clone()])),
        );
        m.raw.set(
            tag::OPCODE_LIST_2,
            Entry::undefined(write_list(&[gain_map])),
        );
        let (dng, warnings) = encode(&image(4, 4, 0.0), &m, Mode::Pixel);
        let ifd = parse(&dng);
        assert_eq!(
            ifd.get(tag::OPCODE_LIST_3).unwrap().data,
            write_list(&[vignette])
        );
        assert!(ifd.get(tag::OPCODE_LIST_2).is_none());
        assert_eq!(
            ifd.get(tag::DNG_BACKWARD_VERSION).unwrap().data,
            vec![1, 3, 0, 0]
        );
        assert_eq!(warnings.len(), 2);
    }
}
