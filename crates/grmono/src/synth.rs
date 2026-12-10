//! Synthetic colour DNGs for tests: a Bayer mosaic with GR IV-like tags,
//! built in memory. Only compiled with the `synth` feature.

use crate::opcodes::{write_list, RawOpcode};
use crate::tiff::{self, tag, ty, Entry, Ifd};
use crate::{CfaPattern, Color};

/// A colour CFA DNG under construction. Fields are public so tests can set
/// exactly the case they need.
#[derive(Clone, Debug)]
pub struct SynthDng {
    pub width: u32,
    pub height: u32,
    /// ActiveArea as top, left, bottom, right.
    pub active_area: [u32; 4],
    /// CFAPattern counted from the ActiveArea corner.
    pub pattern: CfaPattern,
    /// BlackLevel per 2×2 position of the active area (BlackLevelRepeatDim 2×2).
    pub black: [[u16; 2]; 2],
    pub white: u16,
    pub neutral: [f64; 3],
    pub baseline_exposure: f64,
    pub orientation: u16,
    /// DefaultCrop origin and size as (x, y), relative to the active area.
    pub crop: Option<([u32; 2], [u32; 2])>,
    pub linearization: Option<Vec<u16>>,
    pub opcode_list2: Vec<RawOpcode>,
    pub opcode_list3: Vec<RawOpcode>,
    /// 16, or a packed depth such as 12 or 14.
    pub bits: u16,
    /// Full-image samples, row-major, `width * height`.
    pub raw: Vec<u16>,
}

impl SynthDng {
    /// A `width × height` mosaic with a 2-pixel masked border on every side,
    /// an RGGB pattern and daylight-ish white balance.
    pub fn new(width: u32, height: u32) -> SynthDng {
        SynthDng {
            width,
            height,
            active_area: [2, 2, height - 2, width - 2],
            pattern: CfaPattern::bayer([[Color::Red, Color::Green], [Color::Green, Color::Blue]]),
            black: [[512, 514], [510, 512]],
            white: 16383,
            neutral: [0.45, 1.0, 0.62],
            baseline_exposure: -0.35,
            orientation: 1,
            crop: None,
            linearization: None,
            opcode_list2: Vec::new(),
            opcode_list3: Vec::new(),
            bits: 16,
            raw: vec![0; (width * height) as usize],
        }
    }

    /// Like [`new`](Self::new), with the X100S's X-Trans pattern and a
    /// flat black level of 1024.
    pub fn xtrans(width: u32, height: u32) -> SynthDng {
        SynthDng {
            pattern: CfaPattern::from_grid(CfaPattern::XTRANS_X100S),
            black: [[1024; 2]; 2],
            ..SynthDng::new(width, height)
        }
    }

    /// The colour of the full-image photosite at (row, col).
    pub fn color_at(&self, row: u32, col: u32) -> Color {
        let rows = self.pattern.rows as i64;
        let cols = self.pattern.cols as i64;
        let r = (row as i64 - self.active_area[0] as i64).rem_euclid(rows) as usize;
        let c = (col as i64 - self.active_area[1] as i64).rem_euclid(cols) as usize;
        self.pattern.at(r, c)
    }

    /// The black level of the full-image photosite at (row, col).
    pub fn black_at(&self, row: u32, col: u32) -> u16 {
        let r = (row as i64 - self.active_area[0] as i64).rem_euclid(2) as usize;
        let c = (col as i64 - self.active_area[1] as i64).rem_euclid(2) as usize;
        self.black[r][c]
    }

    /// Fills the mosaic from a scene: `scene(row, col, colour)` gives each
    /// photosite's level as a fraction of its range above black, before
    /// white balance. A neutral at level 1 reaches white on its first
    /// channel. Rows and columns are relative to the active area.
    pub fn fill(&mut self, scene: impl Fn(u32, u32, Color) -> f64) -> &mut Self {
        let max = self.neutral.iter().copied().fold(0.0, f64::max);
        for row in 0..self.height {
            for col in 0..self.width {
                let color = self.color_at(row, col);
                let b = self.black_at(row, col) as f64;
                let (ar, ac) = (
                    row.wrapping_sub(self.active_area[0]),
                    col.wrapping_sub(self.active_area[1]),
                );
                let v = scene(ar, ac, color) * self.neutral[color.index()] / max;
                let w = self.white as f64;
                self.raw[(row * self.width + col) as usize] =
                    (b + v * (w - b)).round().clamp(0.0, w) as u16;
            }
        }
        self
    }

    /// Serialises the DNG: a little-endian file with the raw image in IFD0.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut ifd = Ifd::default();
        ifd.set(tag::NEW_SUBFILE_TYPE, Entry::longs(&[0]));
        ifd.set(tag::IMAGE_WIDTH, Entry::longs(&[self.width]));
        ifd.set(tag::IMAGE_LENGTH, Entry::longs(&[self.height]));
        ifd.set(tag::BITS_PER_SAMPLE, Entry::shorts(&[self.bits]));
        ifd.set(tag::COMPRESSION, Entry::shorts(&[1]));
        ifd.set(tag::PHOTOMETRIC, Entry::shorts(&[32803]));
        ifd.set(tag::MAKE, Entry::ascii("RICOH IMAGING COMPANY, LTD."));
        ifd.set(tag::MODEL, Entry::ascii("RICOH GR IV"));
        ifd.set(tag::ORIENTATION, Entry::shorts(&[self.orientation]));
        ifd.set(tag::SAMPLES_PER_PIXEL, Entry::shorts(&[1]));
        ifd.set(tag::PLANAR_CONFIGURATION, Entry::shorts(&[1]));
        ifd.set(
            tag::CFA_REPEAT_PATTERN_DIM,
            Entry::shorts(&[self.pattern.rows as u16, self.pattern.cols as u16]),
        );
        let p: Vec<u8> = self
            .pattern
            .colors
            .iter()
            .map(|c| c.index() as u8)
            .collect();
        ifd.set(tag::CFA_PATTERN, Entry::bytes(&p));
        ifd.set(tag::DNG_VERSION, Entry::bytes(&[1, 4, 0, 0]));
        ifd.set(tag::DNG_BACKWARD_VERSION, Entry::bytes(&[1, 3, 0, 0]));
        ifd.set(tag::UNIQUE_CAMERA_MODEL, Entry::ascii("RICOH GR IV"));
        ifd.set(tag::CFA_PLANE_COLOR, Entry::bytes(&[0, 1, 2]));
        ifd.set(tag::CFA_LAYOUT, Entry::shorts(&[1]));
        ifd.set(tag::BLACK_LEVEL_REPEAT_DIM, Entry::shorts(&[2, 2]));
        let b = self.black;
        ifd.set(
            tag::BLACK_LEVEL,
            Entry::shorts(&[b[0][0], b[0][1], b[1][0], b[1][1]]),
        );
        ifd.set(tag::WHITE_LEVEL, Entry::shorts(&[self.white]));
        ifd.set(tag::AS_SHOT_NEUTRAL, Entry::rationals(&self.neutral));
        ifd.set(
            tag::BASELINE_EXPOSURE,
            Entry::srationals(&[self.baseline_exposure]),
        );
        ifd.set(tag::ACTIVE_AREA, Entry::longs(&self.active_area));
        ifd.set(
            50721,
            Entry::srationals(&[0.9, -0.3, -0.1, -0.4, 1.2, 0.2, -0.1, 0.2, 0.6]),
        );
        ifd.set(50778, Entry::shorts(&[21])); // CalibrationIlluminant1 = D65
        if let Some((o, s)) = self.crop {
            ifd.set(tag::DEFAULT_CROP_ORIGIN, Entry::longs(&o));
            ifd.set(tag::DEFAULT_CROP_SIZE, Entry::longs(&s));
        }
        if let Some(t) = &self.linearization {
            ifd.set(tag::LINEARIZATION_TABLE, Entry::shorts(t));
        }
        if !self.opcode_list2.is_empty() {
            ifd.set(
                tag::OPCODE_LIST_2,
                Entry::undefined(write_list(&self.opcode_list2)),
            );
        }
        if !self.opcode_list3.is_empty() {
            ifd.set(
                tag::OPCODE_LIST_3,
                Entry::undefined(write_list(&self.opcode_list3)),
            );
        }
        ifd.set(33434, Entry::rationals(&[1.0 / 250.0])); // ExposureTime

        let mut exif = Ifd::default();
        exif.set(33437, Entry::rationals(&[2.8])); // FNumber
        exif.set(34855, Entry::shorts(&[200])); // ISO
        exif.set(36867, Entry::ascii("2026:12:05 14:03:21"));
        exif.set(37386, Entry::rationals(&[18.3])); // FocalLength
        exif.set(42036, Entry::ascii("GR LENS 18.3mm F2.8"));
        exif.set(37500, Entry::new(ty::UNDEFINED, 6, b"Ricoh\0".to_vec())); // MakerNote

        let bits = self.bits as usize;
        let row_bytes = (self.width as usize * bits).div_ceil(8);
        let mut data = Vec::with_capacity(row_bytes * self.height as usize);
        for row in self.raw.chunks(self.width as usize) {
            if bits == 16 {
                row.iter().for_each(|v| data.extend(v.to_le_bytes()));
            } else {
                let (mut acc, mut have) = (0u64, 0);
                for &v in row {
                    acc = (acc << bits) | v as u64;
                    have += bits;
                    while have >= 8 {
                        have -= 8;
                        data.push((acc >> have) as u8);
                    }
                }
                if have > 0 {
                    data.push((acc << (8 - have)) as u8);
                }
            }
        }
        tiff::write_single_image(ifd, Some(exif), &data, self.height, row_bytes)
    }
}
