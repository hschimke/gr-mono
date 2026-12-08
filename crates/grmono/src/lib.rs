//! Turn colour Ricoh GR IV DNGs into linear monochrome DNGs without
//! demosaicing, to preview how a GR IV Monochrome would render a shot.
//!
//! The library is bytes in, bytes out: [`convert`] takes the input DNG's
//! bytes and returns the output DNG's bytes plus any [`Warning`]s. It never
//! touches the file system and never prints; that is the CLI's job.
//!
//! Every output value comes only from the photosites of its own pixel
//! ([`Mode::Pixel`]) or its own CFA-aligned 2×2 block ([`Mode::Merge4`]).
//! There is no interpolation between neighbours, and no gamma, sharpening,
//! noise reduction or tone curve: the output stays a linear raw file.

#[doc(hidden)]
pub mod tiff;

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
}
