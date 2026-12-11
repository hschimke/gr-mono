//! Turn colour DNGs into linear monochrome DNGs without demosaicing: Ricoh
//! GR IV files, to preview how a GR IV Monochrome would render a shot, and
//! those of other 2×2 Bayer and X-Trans cameras.
//!
//! The library is bytes in, bytes out: [`convert`] takes the input DNG's
//! bytes and returns the output DNG's bytes plus any [`Warning`]s. It never
//! touches the file system and never prints; that is the CLI's job.
//!
//! Every output value comes only from the photosites of its own pixel
//! ([`Mode::Pixel`]) or its own CFA-aligned 2×2 block ([`Mode::Merge4`],
//! Bayer only).
//! [`Mode::PixelLocal`] is the first exception: each photosite is scaled by a
//! gain smoothed from its neighbourhood, but its detail is still its own.
//! [`Mode::PixelEdge`], experimental, is the second: its gains follow hue
//! edges, and at the few sites whose own channel is too weak to trust, the
//! value itself is built from the neighbourhood. Otherwise nothing is
//! interpolated between neighbours, and there is no gamma, sharpening, noise
//! reduction or tone curve: the output stays a linear raw file.

pub mod cfa;
mod decode;
pub mod edge;
mod encode;
pub mod hdr;
pub mod mdl;
pub mod mono;
pub mod opcodes;
pub mod photon;
#[cfg(feature = "synth")]
pub mod synth;
#[doc(hidden)]
pub mod tiff;

use std::fmt;

pub use cfa::{Cells, CfaImage, CfaPattern, Color};
pub use mono::MonoImage;

/// How photosites become grey pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// One grey pixel per CFA-aligned 2×2 block: half the size in each
    /// dimension, clean tones, no filter grid.
    #[default]
    Merge4,
    /// One grey pixel per photosite at full resolution: maximum detail, with
    /// a filter grid on saturated colours.
    Pixel,
    /// One grey pixel per photosite, each scaled by a gain that varies slowly
    /// across the frame, so there is no filter grid and tones match merge 4.
    /// The only mode that looks at neighbouring photosites: they set the
    /// gains, never a pixel's detail. See [`mono::pixel_local`].
    PixelLocal,
    /// Experimental. One grey pixel per photosite, each divided by a colour
    /// estimated from its neighbours that stays sharp at hue edges, so
    /// coloured detail and colour boundaries leave no grid either. Where a
    /// site's own channel is too weak to trust, its value is built from the
    /// neighbourhood. See [`mono::pixel_edge`].
    PixelEdge,
    /// Experimental. Builds on [`Mode::PixelEdge`] by refining colour carriers
    /// with a tile-wise 2D linear-predictive MDL objective and ratio Huber TV,
    /// cutting residual grid on fine weaves and bright lights. See
    /// [`mono::pixel_mdl`].
    PixelMdl,
    /// Experimental. Builds on [`Mode::PixelEdge`] with Gamma–Poisson quantum
    /// photon-thinning inversion in estimated electron counts, reducing
    /// weak-channel and shadow noise without changing clean frames. See
    /// [`mono::pixel_photon`].
    PixelPhoton,
    /// Experimental. Identical to [`Mode::PixelEdge`] on unclipped blocks,
    /// while recovering partially clipped highlights from unclipped companion
    /// channels instead of falling back to a blocky 2×2 merge 4 staircase. See
    /// [`mono::pixel_hdr`].
    PixelHdr,
}

impl Mode {
    /// The name used on the command line and in output file names.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Merge4 => "merge4",
            Mode::Pixel => "pixel",
            Mode::PixelLocal => "pixel-local",
            Mode::PixelEdge => "pixel-edge",
            Mode::PixelMdl => "pixel-mdl",
            Mode::PixelPhoton => "pixel-photon",
            Mode::PixelHdr => "pixel-hdr",
        }
    }
}

/// Relative weights of the red, green and blue photosites: the filter in
/// front of the lens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl Weights {
    /// No filter.
    pub const NONE: Weights = Weights {
        r: 1.0,
        g: 1.0,
        b: 1.0,
    };

    /// A starting guess at the Monochrome's built-in red filter, to be tuned
    /// by eye against real Monochrome samples.
    pub const RED: Weights = Weights {
        r: 1.0,
        g: 0.1,
        b: 0.02,
    };

    /// The weight of one colour.
    pub fn of(&self, c: Color) -> f32 {
        match c {
            Color::Red => self.r,
            Color::Green => self.g,
            Color::Blue => self.b,
        }
    }

    fn sum(&self) -> f32 {
        self.r + self.g + self.b
    }

    fn validate(&self) -> Result<(), Error> {
        let all = [self.r, self.g, self.b];
        if all.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(Error::InvalidOptions(
                "weights must be finite and not negative".into(),
            ));
        }
        if self.sum() <= 0.0 {
            return Err(Error::InvalidOptions(
                "at least one weight must be above zero".into(),
            ));
        }
        Ok(())
    }
}

impl Default for Weights {
    fn default() -> Self {
        Weights::NONE
    }
}

/// Filter emulation presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Filter {
    #[default]
    None,
    Red,
}

impl Filter {
    pub fn weights(self) -> Weights {
        match self {
            Filter::None => Weights::NONE,
            Filter::Red => Weights::RED,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Filter::None => "none",
            Filter::Red => "red",
        }
    }
}

/// How the output's pixel data is stored. Both are exact: they differ only
/// in file size and in which readers can open them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compression {
    /// Uncompressed strips.
    #[default]
    None,
    /// Lossless JPEG (DNG Compression 7) in 256×256 tiles, as the camera's
    /// own DNGs use. Files come out about 30% smaller on real GR IV shots.
    /// Needs the `rawler` feature, which provides the encoder.
    LosslessJpeg,
}

impl Compression {
    fn validate(self) -> Result<(), Error> {
        if self == Compression::LosslessJpeg && !cfg!(feature = "rawler") {
            return Err(Error::InvalidOptions(
                "lossless JPEG output needs the `rawler` feature".into(),
            ));
        }
        Ok(())
    }
}

/// How finely the output's values are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Black at 1024 and white at 65535, whatever the input: about four
    /// codes per input level on a 14-bit camera, the finest 16 bits allow.
    #[default]
    Full,
    /// One code per input level, made finer by the filter's spread of
    /// weights so a channel the filter scales down keeps its own levels.
    /// The steps dropped are far below the sensor's noise, which is at
    /// least about 2 levels even in deep shadow, so this changes no visible
    /// tone. Files about 20% smaller with lossless JPEG; see the design
    /// notes for measurements.
    Sensor,
}

/// Conversion settings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    pub mode: Mode,
    pub weights: Weights,
    pub compression: Compression,
    pub precision: Precision,
}

/// The result of a conversion.
#[derive(Clone, Debug)]
pub struct Converted {
    /// The complete monochrome DNG file.
    pub dng: Vec<u8>,
    /// Width and height of the stored image, in pixels.
    pub width: u32,
    pub height: u32,
    /// Things the caller may want to tell the user about.
    pub warnings: Vec<Warning>,
}

/// Something that did not stop the conversion but changes its result.
#[derive(Clone, Debug, PartialEq)]
pub enum Warning {
    /// An opcode was dropped instead of carried over.
    OpcodeSkipped {
        list: u8,
        id: u32,
        name: &'static str,
    },
    /// A whole opcode list was dropped: list 1, which acts on the raw mosaic
    /// the output no longer has, or a list 2 or 3 that could not be parsed
    /// (`count` 0).
    OpcodeListSkipped { list: u8, count: usize },
    /// The file has no AsShotNeutral, so white balance was taken as neutral
    /// (1, 1, 1). Highlights may clip early or late.
    NoAsShotNeutral,
    /// BlackLevelDeltaH/V vary across the frame; only their average per 2×2
    /// position was applied.
    BlackLevelDeltaApproximated,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Warning::OpcodeSkipped { list, id, name } => write!(
                f,
                "skipped {name} (opcode {id}) from OpcodeList{list}{}",
                if *id == opcodes::id::GAIN_MAP {
                    "; corners may be darker than the camera's own rendering"
                } else {
                    ""
                }
            ),
            Warning::OpcodeListSkipped { list, count } => write!(
                f,
                "skipped OpcodeList{list} ({count} opcode{}): it applies to the colour mosaic",
                if *count == 1 { "" } else { "s" }
            ),
            Warning::NoAsShotNeutral => write!(
                f,
                "no AsShotNeutral in the file; assumed neutral white balance"
            ),
            Warning::BlackLevelDeltaApproximated => write!(
                f,
                "BlackLevelDeltaH/V vary across the frame; applied their average only"
            ),
        }
    }
}

/// Why a conversion failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("not a TIFF/DNG file")]
    NotTiff,
    #[error("not a DNG file (no DNGVersion tag)")]
    NotDng,
    #[error("malformed DNG: {0}")]
    Malformed(String),
    /// The input already holds a single-channel image, for example one of
    /// this tool's own outputs.
    #[error("already a monochrome DNG")]
    AlreadyMonochrome,
    #[error("unsupported DNG: {0}")]
    Unsupported(String),
    #[error("unsupported compression {0}{hint}", hint = if cfg!(feature = "rawler") { "" } else { " (build with the `rawler` feature to decode compressed files)" })]
    UnsupportedCompression(u32),
    #[error("could not decode raw data: {0}")]
    Decode(String),
    #[error("invalid options: {0}")]
    InvalidOptions(String),
    #[error("could not encode the output: {0}")]
    Encode(String),
}

/// Decodes a colour DNG into its plain CFA buffer, for experiments outside
/// the conversion pipeline. Not part of the stable API.
#[doc(hidden)]
pub fn decode_cfa(input: &[u8]) -> Result<CfaImage, Error> {
    Ok(decode::decode(input)?.cfa)
}

/// Converts a colour DNG into a linear monochrome DNG.
///
/// Returns [`Error::AlreadyMonochrome`] for single-channel inputs, so
/// callers can skip them rather than count them as failures.
pub fn convert(input: &[u8], opts: &Options) -> Result<Converted, Error> {
    opts.weights.validate()?;
    opts.compression.validate()?;
    let decode::Decoded {
        cfa,
        meta,
        mut warnings,
    } = decode::decode(input)?;
    if cfa.is_xtrans() {
        match opts.mode {
            Mode::Merge4
            | Mode::PixelEdge
            | Mode::PixelMdl
            | Mode::PixelPhoton
            | Mode::PixelHdr => {
                return Err(Error::InvalidOptions(format!(
                    "{} needs a 2×2 Bayer file and this one is X-Trans; \
                     use --mode pixel-local (or --preset best)",
                    opts.mode.name()
                )))
            }
            Mode::Pixel | Mode::PixelLocal => {}
        }
    }
    let mono = match opts.mode {
        Mode::Merge4 => mono::merge4(&cfa, opts.weights),
        Mode::Pixel => mono::pixel(&cfa, opts.weights),
        Mode::PixelLocal => mono::pixel_local(&cfa, opts.weights),
        Mode::PixelEdge => mono::pixel_edge(&cfa, opts.weights),
        Mode::PixelMdl => mono::pixel_mdl(&cfa, opts.weights),
        Mode::PixelPhoton => mono::pixel_photon(&cfa, opts.weights),
        Mode::PixelHdr => mono::pixel_hdr(&cfa, opts.weights),
    };
    let levels = match opts.precision {
        Precision::Full => encode::Levels::FULL,
        Precision::Sensor => encode::Levels::sensor(&cfa, opts.weights),
    };
    let (dng, encode_warnings) = encode::encode(&mono, &meta, opts.mode, opts.compression, levels)?;
    warnings.extend(encode_warnings);
    Ok(Converted {
        dng,
        width: mono.width as u32,
        height: mono.height as u32,
        warnings,
    })
}
