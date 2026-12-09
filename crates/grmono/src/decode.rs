//! DNG bytes to a [`CfaImage`] plus the metadata the encoder carries over.
//!
//! Tags are always read here, from this crate's own TIFF parser, so every
//! value the design needs is available: BlackLevel per pattern position,
//! AsShotNeutral, opcode lists, Orientation. Pixel data is decoded natively
//! when it is uncompressed. Otherwise rawler decodes it, if the `rawler`
//! feature is on.
//!
//! CFA phase: DNG anchors both CFAPattern and BlackLevel's repeat pattern at
//! the ActiveArea corner (that is how Adobe's DNG SDK reads it). The image
//! is cropped to the ActiveArea before anything else, so pattern and black
//! levels line up with no shifting, whatever the offset's parity. rawler
//! instead shifts CFAPattern into full-image coordinates; this module does
//! not use rawler's pattern, so the two cannot disagree.

use crate::encode::SourceMeta;
use crate::tiff::{tag, Entry, Ifd, Tiff};
use crate::{CfaImage, CfaPattern, Color, Error, Warning};

pub(crate) struct Decoded {
    pub cfa: CfaImage,
    pub meta: SourceMeta,
    pub warnings: Vec<Warning>,
}

const PHOTOMETRIC_CFA: u32 = 32803;
/// Largest raw image accepted, in photosites.
const MAX_PIXELS: usize = 400_000_000;
const PHOTOMETRIC_LINEAR_RAW: u32 = 34892;

pub(crate) fn decode(input: &[u8]) -> Result<Decoded, Error> {
    let tiff = Tiff::parse(input)?;
    let ifd0 = &tiff.ifds[0];
    if ifd0.get(tag::DNG_VERSION).is_none() {
        return Err(Error::NotDng);
    }
    let raw = find_raw_ifd(&tiff)?;
    let mut warnings = Vec::new();

    let width = req_uint(raw, tag::IMAGE_WIDTH)? as usize;
    let height = req_uint(raw, tag::IMAGE_LENGTH)? as usize;
    // Refuse absurd sizes before allocating anything for them. The GR IV
    // is 26MP; this leaves room for any real camera.
    if width.checked_mul(height).is_none_or(|n| n > MAX_PIXELS) {
        return Err(Error::Unsupported(format!(
            "{width}×{height} image is too large"
        )));
    }
    let [top, left, bottom, right] = match raw.get(tag::ACTIVE_AREA).and_then(Entry::uints) {
        Some(a) if a.len() == 4 => [a[0], a[1], a[2], a[3]].map(|v| v as usize),
        Some(_) => return Err(Error::Malformed("ActiveArea needs 4 values".into())),
        None => [0, 0, height, width],
    };
    if top >= bottom || left >= right || bottom > height || right > width {
        return Err(Error::Malformed(format!(
            "ActiveArea {top},{left},{bottom},{right} outside {width}×{height}"
        )));
    }
    let (aw, ah) = (right - left, bottom - top);

    let pattern = cfa_pattern(raw)?;
    let (mut black, varies) = black_levels(raw, &pattern, aw, ah)?;
    if varies {
        warnings.push(Warning::BlackLevelDeltaApproximated);
    }

    let bits = raw.uint(tag::BITS_PER_SAMPLE).unwrap_or(16);
    let lin_table = raw.get(tag::LINEARIZATION_TABLE).and_then(Entry::uints);
    let default_white = match &lin_table {
        Some(t) => t.iter().copied().max().unwrap_or(0),
        None => (1u32 << bits.min(16)) - 1,
    };
    let white = raw.uint(tag::WHITE_LEVEL).unwrap_or(default_white) as f32;

    let full = pixels(input, raw, width, height, bits)?;
    let mut samples = Vec::with_capacity(aw * ah);
    for row in full.chunks_exact(width).skip(top).take(ah) {
        samples.extend_from_slice(&row[left..right]);
    }
    if let Some(t) = &lin_table {
        if !t.is_empty() {
            let last = t.len() - 1;
            for s in &mut samples {
                *s = t[(*s as usize).min(last)].min(u16::MAX as u32) as u16;
            }
        }
    }

    let neutral = find(raw, ifd0, tag::AS_SHOT_NEUTRAL)
        .and_then(Entry::floats)
        .filter(|n| n.len() == 3)
        .map(|n| [n[0] as f32, n[1] as f32, n[2] as f32]);
    let neutral = neutral.unwrap_or_else(|| {
        warnings.push(Warning::NoAsShotNeutral);
        [1.0; 3]
    });

    // Guard against black levels at or above white (validate rejects them)
    // but let tiny float noise through.
    for b in black.iter_mut() {
        *b = b.max(0.0);
    }
    let cfa = CfaImage {
        width: aw,
        height: ah,
        samples,
        pattern,
        black,
        white,
        neutral,
    };
    cfa.validate()?;

    let floats2 = |t: u16| {
        raw.get(t)
            .and_then(Entry::floats)
            .filter(|v| v.len() == 2 && v.iter().all(|x| x.is_finite() && *x >= 0.0))
            .map(|v| [v[0], v[1]])
    };
    let crop_origin = floats2(tag::DEFAULT_CROP_ORIGIN).unwrap_or([0.0, 0.0]);
    let crop_size = floats2(tag::DEFAULT_CROP_SIZE).unwrap_or([aw as f64, ah as f64]);

    let string = |t: u16| {
        ifd0.get(t)
            .and_then(Entry::string)
            .filter(|s| !s.is_empty())
    };
    let camera_model = string(tag::UNIQUE_CAMERA_MODEL)
        .or_else(|| string(tag::MODEL))
        .unwrap_or_else(|| "Unknown camera".into());

    let mut meta_ifd0 = ifd0.clone();
    meta_ifd0.sub_ifds.clear();
    let exif = meta_ifd0.exif.take().map(|b| *b);
    let mut meta_raw = raw.clone();
    meta_raw.sub_ifds.clear();
    meta_raw.exif = None;

    let meta = SourceMeta {
        baseline_exposure: find(raw, ifd0, tag::BASELINE_EXPOSURE)
            .and_then(|e| e.float(0))
            .unwrap_or(0.0),
        ifd0: meta_ifd0,
        raw: meta_raw,
        exif,
        camera_model,
        crop_origin,
        crop_size,
    };
    Ok(Decoded {
        cfa,
        meta,
        warnings,
    })
}

/// A tag from the raw IFD, falling back to IFD0.
fn find<'a>(raw: &'a Ifd, ifd0: &'a Ifd, t: u16) -> Option<&'a Entry> {
    raw.get(t).or_else(|| ifd0.get(t))
}

fn req_uint(ifd: &Ifd, t: u16) -> Result<u32, Error> {
    ifd.uint(t)
        .ok_or_else(|| Error::Malformed(format!("missing tag {t}")))
}

/// The full-resolution raw image: NewSubFileType 0 with CFA or LinearRaw
/// photometric interpretation, in IFD0's chain or its SubIFDs.
fn find_raw_ifd(tiff: &Tiff) -> Result<&Ifd, Error> {
    let candidate = tiff
        .ifds
        .iter()
        .flat_map(Ifd::walk)
        .filter(|ifd| ifd.uint(tag::NEW_SUBFILE_TYPE).unwrap_or(0) == 0)
        .find(|ifd| {
            matches!(
                ifd.uint(tag::PHOTOMETRIC),
                Some(PHOTOMETRIC_CFA | PHOTOMETRIC_LINEAR_RAW)
            )
        })
        .ok_or_else(|| Error::Malformed("no raw image IFD".into()))?;

    let spp = candidate.uint(tag::SAMPLES_PER_PIXEL).unwrap_or(1);
    match candidate.uint(tag::PHOTOMETRIC) {
        Some(PHOTOMETRIC_LINEAR_RAW) if spp == 1 => Err(Error::AlreadyMonochrome),
        Some(PHOTOMETRIC_LINEAR_RAW) => Err(Error::Unsupported(
            "linear (already demosaiced) DNG; a colour mosaic is needed".into(),
        )),
        _ if spp != 1 => Err(Error::Unsupported(format!(
            "CFA image with {spp} samples per pixel"
        ))),
        _ => Ok(candidate),
    }
}

/// CFAPattern as colours, counted from the ActiveArea corner.
fn cfa_pattern(raw: &Ifd) -> Result<CfaPattern, Error> {
    let dim = raw
        .get(tag::CFA_REPEAT_PATTERN_DIM)
        .and_then(Entry::uints)
        .unwrap_or(vec![2, 2]);
    if dim.len() != 2 || !dim.iter().all(|d| (1..=6).contains(d)) {
        return Err(Error::Unsupported(format!(
            "CFA repeat pattern {dim:?}; only 2×2 Bayer and 6×6 X-Trans are supported"
        )));
    }
    let (rows, cols) = (dim[0] as usize, dim[1] as usize);
    if raw.uint(tag::CFA_LAYOUT).unwrap_or(1) != 1 {
        return Err(Error::Unsupported("non-rectangular CFA layout".into()));
    }
    let plane_colors = raw
        .get(tag::CFA_PLANE_COLOR)
        .and_then(Entry::uints)
        .unwrap_or(vec![0, 1, 2]);
    let pat = raw
        .get(tag::CFA_PATTERN)
        .and_then(Entry::uints)
        .filter(|p| p.len() == rows * cols)
        .ok_or_else(|| Error::Malformed("missing or bad CFAPattern".into()))?;
    let color = |plane: u32| -> Result<Color, Error> {
        match plane_colors.get(plane as usize) {
            Some(0) => Ok(Color::Red),
            Some(1) => Ok(Color::Green),
            Some(2) => Ok(Color::Blue),
            other => Err(Error::Unsupported(format!(
                "CFA colour {other:?}; only red, green and blue are supported"
            ))),
        }
    };
    Ok(CfaPattern {
        rows,
        cols,
        colors: pat.into_iter().map(color).collect::<Result<_, _>>()?,
    })
}

/// BlackLevel for each position of the CFA pattern, plus the average
/// BlackLevelDeltaH/V for each position. The flag says whether the deltas
/// vary enough that the average is only an approximation.
fn black_levels(
    raw: &Ifd,
    pattern: &CfaPattern,
    aw: usize,
    ah: usize,
) -> Result<(Vec<f32>, bool), Error> {
    let (rows, cols) = (pattern.rows, pattern.cols);
    let [br, bc] = match raw.get(tag::BLACK_LEVEL_REPEAT_DIM).and_then(Entry::uints) {
        Some(d) if d.len() == 2 => [d[0] as usize, d[1] as usize],
        _ => [1, 1],
    };
    if br == 0 || bc == 0 || rows % br != 0 || cols % bc != 0 {
        return Err(Error::Unsupported(format!(
            "BlackLevelRepeatDim {br}×{bc} doesn't divide the {rows}×{cols} CFA pattern"
        )));
    }
    let levels = raw
        .get(tag::BLACK_LEVEL)
        .and_then(Entry::floats)
        .unwrap_or(vec![0.0]);
    let mut black = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let i = (r % br) * bc + (c % bc);
            black[r * cols + c] = *levels.get(i).or(levels.first()).unwrap_or(&0.0) as f32;
        }
    }

    // Deltas: average them by phase within the pattern and fold the average
    // into each position, keeping the buffer type's per-position black level.
    let mut varies = false;
    let mut per_phase = |t: u16, len: usize, n: usize| -> Vec<f32> {
        let Some(d) = raw
            .get(t)
            .and_then(Entry::floats)
            .filter(|d| d.len() == len)
        else {
            return vec![0.0; n];
        };
        (0..n)
            .map(|p| {
                let vals: Vec<f64> = d.iter().skip(p).step_by(n).copied().collect();
                let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
                if vals.iter().any(|v| (v - mean).abs() > 0.5) {
                    varies = true;
                }
                mean as f32
            })
            .collect()
    };
    let dh = per_phase(tag::BLACK_LEVEL_DELTA_H, aw, cols);
    let dv = per_phase(tag::BLACK_LEVEL_DELTA_V, ah, rows);
    for r in 0..rows {
        for c in 0..cols {
            black[r * cols + c] += dv[r] + dh[c];
        }
    }
    Ok((black, varies))
}

/// The raw image at full size, before any LinearizationTable.
fn pixels(
    input: &[u8],
    raw: &Ifd,
    width: usize,
    height: usize,
    bits: u32,
) -> Result<Vec<u16>, Error> {
    let compression = raw.uint(tag::COMPRESSION).unwrap_or(1);
    if compression == 1 {
        return uncompressed(input, raw, width, height, bits);
    }
    decode_compressed(input, raw, compression, width, height)
}

#[cfg(feature = "rawler")]
fn decode_compressed(
    input: &[u8],
    raw: &Ifd,
    _compression: u32,
    width: usize,
    height: usize,
) -> Result<Vec<u16>, Error> {
    use rawler::decoders::RawDecodeParams;
    use rawler::rawimage::RawImageData;
    use rawler::rawsource::RawSource;

    // rawler applies the LinearizationTable with random dithering, which
    // would add noise and make output differ run to run. Hand it a copy
    // whose table has a count of zero, which rawler skips, and apply the
    // exact lookup ourselves like the native path does.
    let source = match raw.get(tag::LINEARIZATION_TABLE).and_then(|e| e.position) {
        Some(pos) => {
            let mut patched = input.to_vec();
            patched[pos + 4..pos + 8].fill(0);
            RawSource::new_from_slice(&patched)
        }
        None => RawSource::new_from_slice(input),
    };
    // rawler panics on some inputs it doesn't expect; keep that a decode
    // error rather than taking the caller down with it.
    let image = std::panic::catch_unwind(|| rawler::decode(&source, &RawDecodeParams::default()))
        .map_err(|_| Error::Decode("rawler panicked".into()))?
        .map_err(|e| Error::Decode(e.to_string()))?;
    if image.width != width || image.height != height || image.cpp != 1 {
        return Err(Error::Decode(format!(
            "rawler returned {}×{}×{}, expected {width}×{height}×1",
            image.width, image.height, image.cpp
        )));
    }
    match image.data {
        RawImageData::Integer(data) => Ok(data),
        RawImageData::Float(_) => Err(Error::Unsupported("floating-point raw data".into())),
    }
}

#[cfg(not(feature = "rawler"))]
fn decode_compressed(
    _input: &[u8],
    _raw: &Ifd,
    compression: u32,
    _width: usize,
    _height: usize,
) -> Result<Vec<u16>, Error> {
    Err(Error::UnsupportedCompression(compression))
}

/// Uncompressed strips or tiles, 1 to 16 bits per sample. 8- and 16-bit
/// samples follow the file's byte order. Other depths are packed
/// most-significant bit first, as the DNG spec requires, with each row
/// starting on a byte boundary.
fn uncompressed(
    input: &[u8],
    raw: &Ifd,
    width: usize,
    height: usize,
    bits: u32,
) -> Result<Vec<u16>, Error> {
    if !(1..=16).contains(&bits) {
        return Err(Error::Unsupported(format!("{bits} bits per sample")));
    }
    if raw.uint(tag::SAMPLE_FORMAT).unwrap_or(1) != 1 {
        return Err(Error::Unsupported("non-integer samples".into()));
    }
    let le = raw
        .get(tag::IMAGE_WIDTH)
        .map(|e| e.little_endian)
        .unwrap_or(true);
    let bits = bits as usize;
    // An uncompressed image can't hold more samples than the file has
    // bytes for; check before allocating.
    if (width * height).div_ceil(8) * bits > input.len() {
        return Err(Error::Malformed("image larger than the file".into()));
    }
    let mut out = vec![0u16; width * height];

    let chunk = |off: u32, len: u32| -> Result<&[u8], Error> {
        input
            .get(off as usize..(off as usize).saturating_add(len as usize))
            .ok_or_else(|| Error::Malformed("image data past end of file".into()))
    };
    let list = |t: u16| {
        raw.get(t)
            .and_then(Entry::uints)
            .ok_or_else(|| Error::Malformed(format!("missing tag {t}")))
    };

    if raw.get(tag::TILE_OFFSETS).is_some() {
        let tw = req_uint(raw, tag::TILE_WIDTH)? as usize;
        let th = req_uint(raw, tag::TILE_LENGTH)? as usize;
        if tw == 0 || th == 0 {
            return Err(Error::Malformed("zero tile size".into()));
        }
        let (offs, lens) = (list(tag::TILE_OFFSETS)?, list(tag::TILE_BYTE_COUNTS)?);
        let across = width.div_ceil(tw);
        let tiles = across * height.div_ceil(th);
        if offs.len() < tiles || lens.len() < tiles {
            return Err(Error::Malformed("too few tiles".into()));
        }
        let row_bytes = (tw * bits).div_ceil(8);
        for t in 0..tiles {
            let data = chunk(offs[t], lens[t])?;
            let (x0, y0) = ((t % across) * tw, (t / across) * th);
            let cols = tw.min(width - x0);
            for r in 0..th.min(height - y0) {
                let src = data
                    .get(r * row_bytes..(r + 1) * row_bytes)
                    .ok_or_else(|| Error::Malformed("short tile".into()))?;
                let dst = &mut out[(y0 + r) * width + x0..][..cols];
                unpack_row(src, dst, bits, le);
            }
        }
    } else {
        let rps = raw.uint(tag::ROWS_PER_STRIP).unwrap_or(height as u32) as usize;
        let rps = rps.clamp(1, height.max(1));
        let (offs, lens) = (list(tag::STRIP_OFFSETS)?, list(tag::STRIP_BYTE_COUNTS)?);
        if offs.len() < height.div_ceil(rps) || lens.len() < offs.len() {
            return Err(Error::Malformed("too few strips".into()));
        }
        let row_bytes = (width * bits).div_ceil(8);
        for (s, rows) in out.chunks_mut(rps * width).enumerate() {
            let data = chunk(offs[s], lens[s])?;
            for (r, dst) in rows.chunks_mut(width).enumerate() {
                let src = data
                    .get(r * row_bytes..(r + 1) * row_bytes)
                    .ok_or_else(|| Error::Malformed("short strip".into()))?;
                unpack_row(src, dst, bits, le);
            }
        }
    }
    Ok(out)
}

fn unpack_row(src: &[u8], dst: &mut [u16], bits: usize, le: bool) {
    match bits {
        16 => {
            for (d, &b) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = if le {
                    u16::from_le_bytes(b)
                } else {
                    u16::from_be_bytes(b)
                };
            }
        }
        8 => dst.iter_mut().zip(src).for_each(|(d, &b)| *d = b as u16),
        _ => {
            let mut acc: u32 = 0;
            let mut have = 0;
            let mut bytes = src.iter();
            for d in dst {
                while have < bits {
                    acc = (acc << 8) | *bytes.next().unwrap_or(&0) as u32;
                    have += 8;
                }
                have -= bits;
                *d = ((acc >> have) & ((1 << bits) - 1)) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// rawler also reads uncompressed DNGs, so the native decoder can be
    /// checked against it, and the rawler glue against the native decoder.
    /// With a LinearizationTable both must return the same raw codes:
    /// rawler's own (dithered) lookup must not run.
    #[cfg(all(feature = "rawler", feature = "synth"))]
    #[test]
    fn rawler_and_native_decoders_agree() {
        use crate::synth::SynthDng;
        for lin in [None, Some((0..4096u16).map(|i| i * 3).collect::<Vec<_>>())] {
            let mut s = SynthDng::new(30, 22);
            s.active_area = [1, 3, 21, 29];
            s.white = if lin.is_some() { 12285 } else { 4095 };
            s.black = [[100, 101], [99, 100]];
            s.linearization = lin.clone();
            s.fill(|r, c, _| {
                (r.wrapping_mul(7).wrapping_add(c.wrapping_mul(3)) % 40) as f64 / 40.0
            });
            if let Some(t) = &lin {
                // Store codes, not linear values.
                s.raw
                    .iter_mut()
                    .for_each(|v| *v = (*v / 3).min(t.len() as u16 - 1));
            }
            let bytes = s.to_bytes();
            let tiff = Tiff::parse(&bytes).unwrap();
            let raw = find_raw_ifd(&tiff).unwrap();
            let native = uncompressed(&bytes, raw, 30, 22, 16).unwrap();
            let via_rawler = decode_compressed(&bytes, raw, 1, 30, 22).unwrap();
            assert_eq!(via_rawler, native);
        }
    }

    #[cfg(feature = "synth")]
    #[test]
    fn rejects_oversized_images_before_allocating() {
        use crate::synth::SynthDng;
        let mut s = SynthDng::new(8, 8);
        s.width = 100_000;
        s.height = 100_000;
        s.active_area = [0, 0, 100_000, 100_000];
        s.raw = vec![0; 64];
        // to_bytes writes whatever raw holds; the header claims 10⁹ pixels.
        assert!(matches!(decode(&s.to_bytes()), Err(Error::Unsupported(_))));
        s.width = 20_000;
        s.height = 10_000;
        s.active_area = [0, 0, 10_000, 20_000];
        assert!(matches!(decode(&s.to_bytes()), Err(Error::Malformed(_))));
    }

    #[test]
    fn black_repeat_that_does_not_divide_the_pattern_is_unsupported() {
        let pattern = CfaPattern::from_grid(CfaPattern::XTRANS_X100S);
        let mut raw = Ifd::default();
        raw.set(tag::BLACK_LEVEL_REPEAT_DIM, Entry::shorts(&[4, 4]));
        raw.set(tag::BLACK_LEVEL, Entry::shorts(&[64; 16]));
        assert!(matches!(
            black_levels(&raw, &pattern, 60, 60),
            Err(Error::Unsupported(_))
        ));
        raw.set(tag::BLACK_LEVEL_REPEAT_DIM, Entry::shorts(&[2, 3]));
        raw.set(tag::BLACK_LEVEL, Entry::shorts(&[1, 2, 3, 4, 5, 6]));
        let (black, _) = black_levels(&raw, &pattern, 60, 60).unwrap();
        assert_eq!(black[0..6], [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert_eq!(black[6..12], [4.0, 5.0, 6.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn unpacks_msb_first_packed_rows() {
        // Two 12-bit values 0xABC and 0x123 packed into three bytes.
        let mut d = [0u16; 2];
        unpack_row(&[0xAB, 0xC1, 0x23], &mut d, 12, true);
        assert_eq!(d, [0xABC, 0x123]);
        // Fourteen-bit values crossing byte boundaries.
        let vals = [0x3FFF, 0x0001, 0x2AAA, 0x1555];
        let mut packed = Vec::new();
        let (mut acc, mut have) = (0u64, 0);
        for v in vals {
            acc = (acc << 14) | v as u64;
            have += 14;
            while have >= 8 {
                have -= 8;
                packed.push((acc >> have) as u8);
            }
        }
        let mut d = [0u16; 4];
        unpack_row(&packed, &mut d, 14, true);
        assert_eq!(d, vals);
    }
}
