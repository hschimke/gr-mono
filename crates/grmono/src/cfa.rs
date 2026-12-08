//! The plain CFA buffer the conversion maths works on. It knows nothing
//! about DNG or any decoder.

use crate::Error;

/// A colour filter over one photosite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    Red,
    Green,
    Blue,
}

impl Color {
    /// Index into `[R, G, B]` arrays.
    pub fn index(self) -> usize {
        match self {
            Color::Red => 0,
            Color::Green => 1,
            Color::Blue => 2,
        }
    }
}

/// The active area of a Bayer sensor readout, already linearised.
///
/// Every per-position field is indexed `[row % 2][col % 2]`, counted from
/// the top-left of `samples` (the ActiveArea corner). That is where DNG
/// anchors both BlackLevel's repeat pattern and the CFA pattern, so an odd
/// ActiveArea offset needs no shifting here.
#[derive(Clone, Debug, PartialEq)]
pub struct CfaImage {
    pub width: usize,
    pub height: usize,
    /// Row-major photosite values, `width * height` of them.
    pub samples: Vec<u16>,
    /// Filter colour at each 2×2 position.
    pub pattern: [[Color; 2]; 2],
    /// Black level at each 2×2 position. Indexed by position, not colour,
    /// because the two greens can differ.
    pub black: [[f32; 2]; 2],
    /// White level, after any linearisation table.
    pub white: f32,
    /// AsShotNeutral as `[R, G, B]`: the camera's raw response to a neutral
    /// grey under the shot's light.
    pub neutral: [f32; 3],
}

impl CfaImage {
    /// Checks the buffer is a 2×2 Bayer mosaic with sane levels.
    pub fn validate(&self) -> Result<(), Error> {
        if self.samples.len() != self.width * self.height {
            return Err(Error::Malformed(format!(
                "{} samples for a {}×{} image",
                self.samples.len(),
                self.width,
                self.height
            )));
        }
        if self.width < 2 || self.height < 2 {
            return Err(Error::Malformed("image smaller than one 2×2 block".into()));
        }
        let mut counts = [0; 3];
        for c in self.pattern.iter().flatten() {
            counts[c.index()] += 1;
        }
        if counts != [1, 2, 1] {
            return Err(Error::Unsupported(format!(
                "CFA pattern {:?} is not a Bayer pattern (one red, two green, one blue)",
                self.pattern
            )));
        }
        for b in self.black.iter().flatten() {
            if !b.is_finite() || *b >= self.white {
                return Err(Error::Malformed(format!(
                    "black level {b} is not below white level {}",
                    self.white
                )));
            }
        }
        if self.neutral.iter().any(|n| !n.is_finite() || *n <= 0.0) {
            return Err(Error::Malformed(format!(
                "AsShotNeutral {:?} must be positive",
                self.neutral
            )));
        }
        Ok(())
    }

    /// Filter colour of the photosite at (row, col).
    #[inline]
    pub fn color_at(&self, row: usize, col: usize) -> Color {
        self.pattern[row % 2][col % 2]
    }

    /// For each 2×2 position, the factor that maps a raw value to 0..1:
    /// `v = (raw - black) * scale`.
    pub(crate) fn scales(&self) -> [[f32; 2]; 2] {
        let s = |r: usize, c: usize| 1.0 / (self.white - self.black[r][c]);
        [[s(0, 0), s(0, 1)], [s(1, 0), s(1, 1)]]
    }

    /// The normalised value of one photosite: 0 at black, 1 at white.
    /// Below-black noise stays negative.
    #[inline]
    pub fn normalised(&self, row: usize, col: usize) -> f32 {
        let b = self.black[row % 2][col % 2];
        (self.samples[row * self.width + col] as f32 - b) / (self.white - b)
    }

    /// AsShotNeutral scaled so its largest channel is 1.
    pub fn neutral_unit(&self) -> [f32; 3] {
        let max = self.neutral.iter().copied().fold(f32::MIN, f32::max);
        self.neutral.map(|n| n / max)
    }
}
