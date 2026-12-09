//! DNG opcode lists: parsed and rewritten, never copied as raw bytes.
//!
//! The input's opcodes describe a three-plane colour image. Copied verbatim
//! into a one-plane file they would break the DNG spec, so each kept opcode
//! is parsed and written out again for a single plane.
//!
//! - OpcodeList1 acts on the colour mosaic, which the output no longer has:
//!   it is dropped with a warning.
//! - From OpcodeList2, FixVignetteRadial moves to the front of OpcodeList3:
//!   it is a gain in normalised coordinates, so it applies the same way to
//!   the linear mono image. The rest of list 2 is dropped with a warning.
//! - In OpcodeList3, FixVignetteRadial is kept and a three-plane
//!   WarpRectilinear becomes one plane with the green plane's coefficients.
//!   Everything else (GainMap included) is dropped with a warning.
//!
//! Both kept opcodes use normalised coordinates, so merge 4's halving leaves
//! them unchanged. An opcode with fields in pixels would need halving in
//! merge 4; none is kept yet.

use crate::{Error, Warning};

/// Opcode ids from the DNG specification.
#[allow(missing_docs)]
pub mod id {
    pub const WARP_RECTILINEAR: u32 = 1;
    pub const WARP_FISHEYE: u32 = 2;
    pub const FIX_VIGNETTE_RADIAL: u32 = 3;
    pub const FIX_BAD_PIXELS_CONSTANT: u32 = 4;
    pub const FIX_BAD_PIXELS_LIST: u32 = 5;
    pub const TRIM_BOUNDS: u32 = 6;
    pub const MAP_TABLE: u32 = 7;
    pub const MAP_POLYNOMIAL: u32 = 8;
    pub const GAIN_MAP: u32 = 9;
    pub const DELTA_PER_ROW: u32 = 10;
    pub const DELTA_PER_COLUMN: u32 = 11;
    pub const SCALE_PER_ROW: u32 = 12;
    pub const SCALE_PER_COLUMN: u32 = 13;
    pub const WARP_RECTILINEAR_2: u32 = 14;
}

/// The specification's name for an opcode id.
pub fn name(opcode: u32) -> &'static str {
    match opcode {
        id::WARP_RECTILINEAR => "WarpRectilinear",
        id::WARP_FISHEYE => "WarpFisheye",
        id::FIX_VIGNETTE_RADIAL => "FixVignetteRadial",
        id::FIX_BAD_PIXELS_CONSTANT => "FixBadPixelsConstant",
        id::FIX_BAD_PIXELS_LIST => "FixBadPixelsList",
        id::TRIM_BOUNDS => "TrimBounds",
        id::MAP_TABLE => "MapTable",
        id::MAP_POLYNOMIAL => "MapPolynomial",
        id::GAIN_MAP => "GainMap",
        id::DELTA_PER_ROW => "DeltaPerRow",
        id::DELTA_PER_COLUMN => "DeltaPerColumn",
        id::SCALE_PER_ROW => "ScalePerRow",
        id::SCALE_PER_COLUMN => "ScalePerColumn",
        id::WARP_RECTILINEAR_2 => "WarpRectilinear2",
        _ => "unknown opcode",
    }
}

/// One opcode as stored: id, the DNG version it needs, flags and its
/// big-endian parameter bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct RawOpcode {
    pub id: u32,
    pub version: [u8; 4],
    pub flags: u32,
    pub params: Vec<u8>,
}

/// An opcode this tool understands well enough to carry over.
#[derive(Clone, Debug, PartialEq)]
pub enum Opcode {
    /// `k0..k4` radial gain polynomial around the normalised centre.
    FixVignetteRadial {
        flags: u32,
        k: [f64; 5],
        center: [f64; 2],
    },
    /// Radial and tangential distortion for one plane: `kr0..kr3, kt0, kt1`.
    WarpRectilinear {
        flags: u32,
        coefficients: [f64; 6],
        center: [f64; 2],
    },
}

/// Splits an opcode list into its opcodes. Opcode lists are big-endian
/// whatever the file's byte order.
pub fn parse_list(bytes: &[u8]) -> Result<Vec<RawOpcode>, Error> {
    let bad = |what: &str| Error::Malformed(format!("opcode list: {what}"));
    let mut r = BeReader { b: bytes, at: 0 };
    let count = r.u32().ok_or_else(|| bad("missing count"))?;
    let mut ops = Vec::new();
    for _ in 0..count {
        let id = r.u32().ok_or_else(|| bad("truncated header"))?;
        let version = r
            .u32()
            .ok_or_else(|| bad("truncated header"))?
            .to_be_bytes();
        let flags = r.u32().ok_or_else(|| bad("truncated header"))?;
        let len = r.u32().ok_or_else(|| bad("truncated header"))? as usize;
        let params = r.take(len).ok_or_else(|| bad("truncated parameters"))?;
        ops.push(RawOpcode {
            id,
            version,
            flags,
            params: params.to_vec(),
        });
    }
    Ok(ops)
}

impl Opcode {
    /// Parses a kept opcode. `None` if this tool doesn't carry it over or
    /// its parameters don't fit a one-plane image.
    pub fn parse(raw: &RawOpcode) -> Option<Opcode> {
        let mut r = BeReader {
            b: &raw.params,
            at: 0,
        };
        let op = match raw.id {
            id::FIX_VIGNETTE_RADIAL => {
                let mut k = [0.0; 5];
                for v in &mut k {
                    *v = r.f64()?;
                }
                Opcode::FixVignetteRadial {
                    flags: raw.flags,
                    k,
                    center: [r.f64()?, r.f64()?],
                }
            }
            id::WARP_RECTILINEAR => {
                let planes = r.u32()? as usize;
                let mut all = Vec::with_capacity(planes.min(4));
                for _ in 0..planes.min(4) {
                    let mut c = [0.0; 6];
                    for v in &mut c {
                        *v = r.f64()?;
                    }
                    all.push(c);
                }
                let coefficients = match planes {
                    1 => all[0],
                    // Planes are R, G, B: keep green, the mono sensor's
                    // closest stand-in.
                    3 => all[1],
                    _ => return None,
                };
                Opcode::WarpRectilinear {
                    flags: raw.flags,
                    coefficients,
                    center: [r.f64()?, r.f64()?],
                }
            }
            _ => return None,
        };
        (r.at == raw.params.len()).then_some(op)
    }

    /// Serialises the opcode for a one-plane image.
    pub fn to_raw(&self) -> RawOpcode {
        let mut p = Vec::new();
        let (id, flags) = match self {
            Opcode::FixVignetteRadial { flags, k, center } => {
                k.iter()
                    .chain(center)
                    .for_each(|v| p.extend(v.to_be_bytes()));
                (id::FIX_VIGNETTE_RADIAL, *flags)
            }
            Opcode::WarpRectilinear {
                flags,
                coefficients,
                center,
            } => {
                p.extend(1u32.to_be_bytes());
                coefficients
                    .iter()
                    .chain(center)
                    .for_each(|v| p.extend(v.to_be_bytes()));
                (id::WARP_RECTILINEAR, *flags)
            }
        };
        RawOpcode {
            id,
            // Both opcodes were introduced in DNG 1.3.
            version: [1, 3, 0, 0],
            flags,
            params: p,
        }
    }
}

/// Serialises an opcode list.
pub fn write_list(ops: &[RawOpcode]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((ops.len() as u32).to_be_bytes());
    for op in ops {
        out.extend(op.id.to_be_bytes());
        out.extend(op.version);
        out.extend(op.flags.to_be_bytes());
        out.extend((op.params.len() as u32).to_be_bytes());
        out.extend(&op.params);
    }
    out
}

/// Picks the opcodes of OpcodeList3 that carry over to a mono file.
pub fn rewrite_list3(input: &[u8]) -> Result<(Vec<Opcode>, Vec<Warning>), Error> {
    let mut kept = Vec::new();
    let mut warnings = Vec::new();
    for raw in parse_list(input)? {
        match Opcode::parse(&raw) {
            Some(op) => kept.push(op),
            None => warnings.push(Warning::OpcodeSkipped {
                list: 3,
                id: raw.id,
                name: name(raw.id),
            }),
        }
    }
    Ok((kept, warnings))
}

/// Picks the opcodes of OpcodeList2 that carry over to a mono file, where
/// they go to the front of OpcodeList3. Only FixVignetteRadial does: it is
/// a gain in normalised coordinates, so it applies the same way to the
/// linear mono image. Everything else is dropped with a warning.
pub fn promote_list2(input: &[u8]) -> Result<(Vec<Opcode>, Vec<Warning>), Error> {
    let mut kept = Vec::new();
    let mut warnings = Vec::new();
    for raw in parse_list(input)? {
        match Opcode::parse(&raw) {
            Some(op @ Opcode::FixVignetteRadial { .. }) => kept.push(op),
            _ => warnings.push(Warning::OpcodeSkipped {
                list: 2,
                id: raw.id,
                name: name(raw.id),
            }),
        }
    }
    Ok((kept, warnings))
}

struct BeReader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> BeReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?))
    }

    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_be_bytes(self.take(8)?.try_into().ok()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(id: u32, flags: u32, params: Vec<u8>) -> RawOpcode {
        RawOpcode {
            id,
            version: [1, 3, 0, 0],
            flags,
            params,
        }
    }

    fn f64s(v: &[f64]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_be_bytes()).collect()
    }

    fn warp(planes: &[[f64; 6]]) -> RawOpcode {
        let mut p = (planes.len() as u32).to_be_bytes().to_vec();
        for c in planes {
            p.extend(f64s(c));
        }
        p.extend(f64s(&[0.5, 0.5]));
        raw(id::WARP_RECTILINEAR, 1, p)
    }

    #[test]
    fn keeps_vignette_and_reduces_warp_to_the_green_plane() {
        let vignette = raw(
            id::FIX_VIGNETTE_RADIAL,
            0,
            f64s(&[0.1, 0.2, 0.3, 0.0, 0.0, 0.48, 0.52]),
        );
        let red = [1.0, 0.01, 0.0, 0.0, 0.0, 0.0];
        let green = [1.0, 0.02, 0.0, 0.0, 0.0, 0.0];
        let blue = [1.0, 0.03, 0.0, 0.0, 0.0, 0.0];
        let gain_map = raw(id::GAIN_MAP, 0, vec![0; 16]);
        let list = write_list(&[
            vignette.clone(),
            warp(&[red, green, blue]),
            gain_map,
            raw(99, 0, vec![]),
        ]);

        let (kept, warnings) = rewrite_list3(&list).unwrap();
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].to_raw(), vignette);
        assert_eq!(kept[1].to_raw(), warp(&[green]));
        assert_eq!(
            warnings,
            vec![
                Warning::OpcodeSkipped {
                    list: 3,
                    id: id::GAIN_MAP,
                    name: "GainMap"
                },
                Warning::OpcodeSkipped {
                    list: 3,
                    id: 99,
                    name: "unknown opcode"
                },
            ]
        );
    }

    #[test]
    fn other_list_2_opcodes_are_skipped_one_by_one() {
        let vignette = raw(
            id::FIX_VIGNETTE_RADIAL,
            0,
            f64s(&[0.1, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]),
        );
        let list = write_list(&[raw(id::GAIN_MAP, 0, vec![0; 16]), vignette.clone()]);
        let (kept, warnings) = promote_list2(&list).unwrap();
        assert_eq!(
            kept.iter().map(Opcode::to_raw).collect::<Vec<_>>(),
            [vignette]
        );
        assert_eq!(
            warnings,
            [Warning::OpcodeSkipped {
                list: 2,
                id: id::GAIN_MAP,
                name: "GainMap"
            }]
        );
        // A list-3-only opcode is not promoted out of list 2.
        let (kept, warnings) = promote_list2(&write_list(&[warp(&[[1.0; 6]])])).unwrap();
        assert!(kept.is_empty());
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn written_lists_parse_back() {
        let ops = vec![warp(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])];
        assert_eq!(parse_list(&write_list(&ops)).unwrap(), ops);
    }

    #[test]
    fn rejects_truncated_lists_and_odd_plane_counts() {
        let list = write_list(&[warp(&[[0.0; 6]; 3])]);
        assert!(parse_list(&list[..list.len() - 1]).is_err());
        assert_eq!(Opcode::parse(&warp(&[[0.0; 6]; 2])), None);
    }
}
