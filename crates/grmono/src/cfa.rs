//! The plain CFA buffer the conversion maths works on: a 2×2 Bayer or 6×6
//! X-Trans mosaic. It knows nothing about DNG or any decoder.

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
    /// The Fujifilm X100S's X-Trans pattern, as its DNGs give it from the
    /// ActiveArea corner.
    pub const XTRANS_X100S: [[Color; 6]; 6] = {
        use Color::{Blue as B, Green as G, Red as R};
        [
            [R, G, R, B, G, B],
            [G, B, G, G, R, G],
            [G, R, G, G, B, G],
            [B, G, B, R, G, R],
            [G, R, G, G, B, G],
            [G, B, G, G, R, G],
        ]
    };

    /// A 2×2 pattern.
    pub fn bayer(p: [[Color; 2]; 2]) -> CfaPattern {
        CfaPattern::from_grid(p)
    }

    /// A pattern from its rows.
    pub fn from_grid<const R: usize, const C: usize>(p: [[Color; C]; R]) -> CfaPattern {
        CfaPattern {
            rows: R,
            cols: C,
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

    /// For a 6×6 X-Trans pattern, where its 3×3 cells start: the first
    /// `[row, col]` offset, in row-major order, at which every cell holds two
    /// red, five green and two blue photosites. `None` for anything else.
    pub fn xtrans_origin(&self) -> Option<[usize; 2]> {
        if (self.rows, self.cols) != (6, 6) {
            return None;
        }
        let balanced = |dy: usize, dx: usize| {
            [0, 3].iter().all(|&cy| {
                [0, 3].iter().all(|&cx| {
                    let mut counts = [0; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            counts[self.at(dy + cy + i, dx + cx + j).index()] += 1;
                        }
                    }
                    counts == [2, 5, 2]
                })
            })
        };
        (0..3)
            .flat_map(|dy| (0..3).map(move |dx| [dy, dx]))
            .find(|&[dy, dx]| balanced(dy, dx))
    }
}

/// How pixel-local groups photosites: square cells of `size` photosites a
/// side, starting at `origin` (`[row, col]`), each with `slots` gains.
/// Bayer cells are the 2×2 blocks with one slot per position. X-Trans cells
/// are 3×3 with one slot per colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cells {
    pub size: usize,
    pub origin: [usize; 2],
    pub slots: usize,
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
    /// Checks the buffer is a 2×2 Bayer or 6×6 X-Trans mosaic with sane
    /// levels.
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
        let (rows, cols) = (self.pattern.rows, self.pattern.cols);
        if (rows, cols) == (2, 2) && !self.pattern.is_bayer() {
            return Err(Error::Unsupported(format!(
                "CFA pattern {:?} is not a Bayer pattern (one red, two green, one blue)",
                self.pattern.colors
            )));
        }
        if !self.pattern.is_bayer() && self.pattern.xtrans_origin().is_none() {
            return Err(Error::Unsupported(format!(
                "CFA repeat pattern {rows}×{cols} is neither 2×2 Bayer nor X-Trans"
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

    /// Whether this is an X-Trans mosaic rather than Bayer. Only meaningful
    /// once [`validate`](Self::validate) has passed.
    #[inline]
    pub fn is_xtrans(&self) -> bool {
        self.pattern.rows != 2
    }

    /// How pixel-local groups the photosites. Only meaningful once
    /// [`validate`](Self::validate) has passed.
    pub fn cells(&self) -> Cells {
        match self.pattern.xtrans_origin() {
            Some(origin) if self.is_xtrans() => Cells {
                size: 3,
                origin,
                slots: 3,
            },
            _ => Cells {
                size: 2,
                origin: [0, 0],
                slots: 4,
            },
        }
    }

    /// Which of its cell's gain slots the photosite at (row, col) uses: its
    /// position in the 2×2 block for Bayer, its colour for X-Trans.
    #[inline]
    pub fn slot_at(&self, row: usize, col: usize) -> usize {
        if self.is_xtrans() {
            self.color_at(row, col).index()
        } else {
            (row % 2) * 2 + col % 2
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xtrans_cells_start_one_column_in() {
        let cfa = CfaImage {
            width: 12,
            height: 12,
            samples: vec![0; 144],
            pattern: CfaPattern::from_grid(CfaPattern::XTRANS_X100S),
            black: vec![0.0; 36],
            white: 4095.0,
            neutral: [0.5, 1.0, 0.7],
        };
        cfa.validate().unwrap();
        assert_eq!(
            cfa.cells(),
            Cells {
                size: 3,
                origin: [0, 1],
                slots: 3
            }
        );
        for r in 0..12 {
            for c in 0..12 {
                assert_eq!(cfa.slot_at(r, c), cfa.color_at(r, c).index());
            }
        }
    }

    #[test]
    fn bayer_cells_are_the_2x2_blocks() {
        use Color::*;
        let cfa = CfaImage {
            width: 4,
            height: 4,
            samples: vec![0; 16],
            pattern: CfaPattern::bayer([[Green, Red], [Blue, Green]]),
            black: vec![0.0; 4],
            white: 4095.0,
            neutral: [0.5, 1.0, 0.7],
        };
        assert_eq!(
            cfa.cells(),
            Cells {
                size: 2,
                origin: [0, 0],
                slots: 4
            }
        );
        assert_eq!(cfa.slot_at(3, 2), 2);
    }

    #[test]
    fn a_6x6_pattern_without_balanced_cells_is_unsupported() {
        let mut grid = CfaPattern::XTRANS_X100S;
        grid[0][0] = Color::Blue;
        let cfa = CfaImage {
            width: 12,
            height: 12,
            samples: vec![0; 144],
            pattern: CfaPattern::from_grid(grid),
            black: vec![0.0; 36],
            white: 4095.0,
            neutral: [0.5, 1.0, 0.7],
        };
        assert!(matches!(cfa.validate(), Err(Error::Unsupported(_))));
    }
}
