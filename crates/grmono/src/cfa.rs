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

/// The colour filter layout: a `rows × cols` tile of colours that repeats
/// across the sensor, counted from the ActiveArea corner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfaPattern {
    pub rows: usize,
    pub cols: usize,
    /// Row-major, `rows * cols` of them.
    pub colors: Vec<Color>,
}

impl CfaPattern {
    /// A 2×2 pattern.
    pub fn bayer(p: [[Color; 2]; 2]) -> CfaPattern {
        CfaPattern {
            rows: 2,
            cols: 2,
            colors: p.concat(),
        }
    }

    /// Position of the photosite at (row, col) within the pattern tile.
    #[inline]
    pub fn index(&self, row: usize, col: usize) -> usize {
        (row % self.rows) * self.cols + col % self.cols
    }

    /// Filter colour of the photosite at (row, col).
    #[inline]
    pub fn at(&self, row: usize, col: usize) -> Color {
        self.colors[self.index(row, col)]
    }

    /// How many photosites of each colour, as `[R, G, B]`.
    pub fn counts(&self) -> [usize; 3] {
        let mut counts = [0; 3];
        for c in &self.colors {
            counts[c.index()] += 1;
        }
        counts
    }

    /// A 2×2 pattern with one red, two greens and one blue.
    pub fn is_bayer(&self) -> bool {
        self.rows == 2 && self.cols == 2 && self.counts() == [1, 2, 1]
    }
}

/// The active area of a sensor readout, already linearised.
///
/// Every per-position field is indexed by [`CfaPattern::index`], counted
/// from the top-left of `samples` (the ActiveArea corner). That is where DNG
/// anchors both BlackLevel's repeat pattern and the CFA pattern, so an odd
/// ActiveArea offset needs no shifting here.
#[derive(Clone, Debug, PartialEq)]
pub struct CfaImage {
    pub width: usize,
    pub height: usize,
    /// Row-major photosite values, `width * height` of them.
    pub samples: Vec<u16>,
    /// Filter colour at each pattern position.
    pub pattern: CfaPattern,
    /// Black level at each pattern position, `pattern.rows * pattern.cols`
    /// of them. Indexed by position, not colour, because the two greens of
    /// a Bayer pattern can differ.
    pub black: Vec<f32>,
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
        if self.pattern.colors.len() != self.pattern.rows * self.pattern.cols
            || self.black.len() != self.pattern.colors.len()
        {
            return Err(Error::Malformed(
                "CFA pattern and black levels don't match the pattern size".into(),
            ));
        }
        if !self.pattern.is_bayer() {
            return Err(Error::Unsupported(format!(
                "CFA pattern {:?} is not a Bayer pattern (one red, two green, one blue)",
                self.pattern.colors
            )));
        }
        for b in &self.black {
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
        self.pattern.at(row, col)
    }

    /// Black level of the photosite at (row, col).
    #[inline]
    pub fn black_at(&self, row: usize, col: usize) -> f32 {
        self.black[self.pattern.index(row, col)]
    }

    /// For each pattern position, the factor that maps a raw value to 0..1:
    /// `v = (raw - black) * scale`.
    pub(crate) fn scales(&self) -> Vec<f32> {
        self.black.iter().map(|b| 1.0 / (self.white - b)).collect()
    }

    /// The normalised value of one photosite: 0 at black, 1 at white.
    /// Below-black noise stays negative.
    #[inline]
    pub fn normalised(&self, row: usize, col: usize) -> f32 {
        let b = self.black_at(row, col);
        (self.samples[row * self.width + col] as f32 - b) / (self.white - b)
    }

    /// AsShotNeutral scaled so its largest channel is 1.
    pub fn neutral_unit(&self) -> [f32; 3] {
        let max = self.neutral.iter().copied().fold(f32::MIN, f32::max);
        self.neutral.map(|n| n / max)
    }
}
