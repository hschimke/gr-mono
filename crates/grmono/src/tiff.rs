//! A minimal TIFF/DNG container reader and writer.
//!
//! Only what this tool needs: classic (non-Big) TIFF, IFD chains, SubIFDs and
//! the EXIF IFD. Entries keep their raw bytes so they can be carried over to
//! the output, converted to little-endian, without knowing every tag.
//!
//! The pure-Rust `dng` crate named in the design is AGPL-3.0; writing the
//! container here keeps the library's licence open and gives full control
//! over LinearRaw, single-sample images and opcode lists.

use std::collections::BTreeMap;

use crate::Error;

/// TIFF field types.
pub mod ty {
    pub const BYTE: u16 = 1;
    pub const ASCII: u16 = 2;
    pub const SHORT: u16 = 3;
    pub const LONG: u16 = 4;
    pub const RATIONAL: u16 = 5;
    pub const SBYTE: u16 = 6;
    pub const UNDEFINED: u16 = 7;
    pub const SSHORT: u16 = 8;
    pub const SLONG: u16 = 9;
    pub const SRATIONAL: u16 = 10;
    pub const FLOAT: u16 = 11;
    pub const DOUBLE: u16 = 12;
    pub const IFD: u16 = 13;
}

/// Tags used by the reader and writer.
#[allow(missing_docs)]
pub mod tag {
    pub const NEW_SUBFILE_TYPE: u16 = 254;
    pub const IMAGE_WIDTH: u16 = 256;
    pub const IMAGE_LENGTH: u16 = 257;
    pub const BITS_PER_SAMPLE: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const MAKE: u16 = 271;
    pub const MODEL: u16 = 272;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const SAMPLES_PER_PIXEL: u16 = 277;
    pub const ROWS_PER_STRIP: u16 = 278;
    pub const STRIP_BYTE_COUNTS: u16 = 279;
    pub const PLANAR_CONFIGURATION: u16 = 284;
    pub const SOFTWARE: u16 = 305;
    pub const DATE_TIME: u16 = 306;
    pub const TILE_WIDTH: u16 = 322;
    pub const TILE_LENGTH: u16 = 323;
    pub const TILE_OFFSETS: u16 = 324;
    pub const TILE_BYTE_COUNTS: u16 = 325;
    pub const SUB_IFDS: u16 = 330;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const CFA_REPEAT_PATTERN_DIM: u16 = 33421;
    pub const CFA_PATTERN: u16 = 33422;
    pub const EXIF_IFD: u16 = 34665;
    pub const DNG_VERSION: u16 = 50706;
    pub const DNG_BACKWARD_VERSION: u16 = 50707;
    pub const UNIQUE_CAMERA_MODEL: u16 = 50708;
    pub const CFA_PLANE_COLOR: u16 = 50710;
    pub const CFA_LAYOUT: u16 = 50711;
    pub const LINEARIZATION_TABLE: u16 = 50712;
    pub const BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
    pub const BLACK_LEVEL: u16 = 50714;
    pub const BLACK_LEVEL_DELTA_H: u16 = 50715;
    pub const BLACK_LEVEL_DELTA_V: u16 = 50716;
    pub const WHITE_LEVEL: u16 = 50717;
    pub const DEFAULT_CROP_ORIGIN: u16 = 50719;
    pub const DEFAULT_CROP_SIZE: u16 = 50720;
    pub const AS_SHOT_NEUTRAL: u16 = 50728;
    pub const AS_SHOT_WHITE_XY: u16 = 50729;
    pub const BASELINE_EXPOSURE: u16 = 50730;
    pub const ACTIVE_AREA: u16 = 50829;
    pub const OPCODE_LIST_1: u16 = 51008;
    pub const OPCODE_LIST_2: u16 = 51009;
    pub const OPCODE_LIST_3: u16 = 51022;
}

/// Size in bytes of one value of a TIFF field type, or `None` if unknown.
pub fn type_size(typ: u16) -> Option<usize> {
    Some(match typ {
        ty::BYTE | ty::ASCII | ty::SBYTE | ty::UNDEFINED => 1,
        ty::SHORT | ty::SSHORT => 2,
        ty::LONG | ty::SLONG | ty::FLOAT | ty::IFD => 4,
        ty::RATIONAL | ty::SRATIONAL | ty::DOUBLE => 8,
        _ => return None,
    })
}

/// Size of the scalar a value is byte-swapped in units of (rationals are two
/// 32-bit halves).
fn swap_unit(typ: u16) -> usize {
    match typ {
        ty::RATIONAL | ty::SRATIONAL => 4,
        t => type_size(t).unwrap_or(1),
    }
}

/// One IFD entry: its type, count and value bytes in the file's byte order.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub typ: u16,
    pub count: u32,
    pub data: Vec<u8>,
    pub little_endian: bool,
    /// Where the 12-byte directory entry sits in the file it was read from.
    pub position: Option<usize>,
}

impl Entry {
    /// Builds a little-endian entry.
    pub fn new(typ: u16, count: u32, data: Vec<u8>) -> Self {
        Entry {
            typ,
            count,
            data,
            little_endian: true,
            position: None,
        }
    }

    pub fn shorts(v: &[u16]) -> Self {
        Self::new(
            ty::SHORT,
            v.len() as u32,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }

    pub fn longs(v: &[u32]) -> Self {
        Self::new(
            ty::LONG,
            v.len() as u32,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }

    pub fn bytes(v: &[u8]) -> Self {
        Self::new(ty::BYTE, v.len() as u32, v.to_vec())
    }

    pub fn undefined(v: Vec<u8>) -> Self {
        Self::new(ty::UNDEFINED, v.len() as u32, v)
    }

    /// A NUL-terminated ASCII string.
    pub fn ascii(s: &str) -> Self {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        Self::new(ty::ASCII, v.len() as u32, v)
    }

    /// Signed rationals, approximated with a fixed denominator.
    pub fn srationals(v: &[f64]) -> Self {
        let mut data = Vec::with_capacity(v.len() * 8);
        for &x in v {
            let den: i32 = 1_000_000;
            let num = (x * den as f64).round() as i32;
            data.extend(num.to_le_bytes());
            data.extend(den.to_le_bytes());
        }
        Self::new(ty::SRATIONAL, v.len() as u32, data)
    }

    /// Unsigned rationals, approximated with a fixed denominator.
    pub fn rationals(v: &[f64]) -> Self {
        let mut data = Vec::with_capacity(v.len() * 8);
        for &x in v {
            let den: u32 = 1_000_000;
            let num = (x.max(0.0) * den as f64).round() as u32;
            data.extend(num.to_le_bytes());
            data.extend(den.to_le_bytes());
        }
        Self::new(ty::RATIONAL, v.len() as u32, data)
    }

    fn u16_at(&self, i: usize) -> u16 {
        let b = [self.data[i], self.data[i + 1]];
        if self.little_endian {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }
    }

    fn u32_at(&self, i: usize) -> u32 {
        let b = [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ];
        if self.little_endian {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    }

    fn u64_at(&self, i: usize) -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.data[i..i + 8]);
        if self.little_endian {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        }
    }

    /// Value `i` as an unsigned integer, if the type is an integer type.
    pub fn uint(&self, i: usize) -> Option<u32> {
        if i >= self.count as usize {
            return None;
        }
        match self.typ {
            ty::BYTE | ty::UNDEFINED => Some(self.data[i] as u32),
            ty::SHORT => Some(self.u16_at(i * 2) as u32),
            ty::LONG | ty::IFD => Some(self.u32_at(i * 4)),
            _ => None,
        }
    }

    /// Value `i` as a float, for any numeric type.
    pub fn float(&self, i: usize) -> Option<f64> {
        if i >= self.count as usize {
            return None;
        }
        Some(match self.typ {
            ty::BYTE | ty::UNDEFINED => self.data[i] as f64,
            ty::SBYTE => self.data[i] as i8 as f64,
            ty::SHORT => self.u16_at(i * 2) as f64,
            ty::SSHORT => self.u16_at(i * 2) as i16 as f64,
            ty::LONG | ty::IFD => self.u32_at(i * 4) as f64,
            ty::SLONG => self.u32_at(i * 4) as i32 as f64,
            ty::RATIONAL => {
                let (n, d) = (self.u32_at(i * 8), self.u32_at(i * 8 + 4));
                if d == 0 {
                    return None;
                }
                n as f64 / d as f64
            }
            ty::SRATIONAL => {
                let (n, d) = (self.u32_at(i * 8) as i32, self.u32_at(i * 8 + 4) as i32);
                if d == 0 {
                    return None;
                }
                n as f64 / d as f64
            }
            ty::FLOAT => f32::from_bits(self.u32_at(i * 4)) as f64,
            ty::DOUBLE => f64::from_bits(self.u64_at(i * 8)),
            _ => return None,
        })
    }

    /// All values as unsigned integers.
    pub fn uints(&self) -> Option<Vec<u32>> {
        (0..self.count as usize).map(|i| self.uint(i)).collect()
    }

    /// All values as floats.
    pub fn floats(&self) -> Option<Vec<f64>> {
        (0..self.count as usize).map(|i| self.float(i)).collect()
    }

    /// An ASCII value, up to its first NUL.
    pub fn string(&self) -> Option<String> {
        if self.typ != ty::ASCII {
            return None;
        }
        let end = self
            .data
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.data.len());
        Some(
            String::from_utf8_lossy(&self.data[..end])
                .trim()
                .to_string(),
        )
    }

    /// The same entry with its value bytes in little-endian order.
    pub fn to_little_endian(&self) -> Entry {
        if self.little_endian {
            return self.clone();
        }
        let unit = swap_unit(self.typ);
        let mut data = self.data.clone();
        if unit > 1 {
            for chunk in data.chunks_exact_mut(unit) {
                chunk.reverse();
            }
        }
        Entry {
            typ: self.typ,
            count: self.count,
            data,
            little_endian: true,
            position: None,
        }
    }
}

/// One image file directory, with the sub-directories this tool follows.
#[derive(Clone, Debug, Default)]
pub struct Ifd {
    pub entries: BTreeMap<u16, Entry>,
    pub sub_ifds: Vec<Ifd>,
    pub exif: Option<Box<Ifd>>,
}

impl Ifd {
    pub fn get(&self, tag: u16) -> Option<&Entry> {
        self.entries.get(&tag)
    }

    pub fn uint(&self, tag: u16) -> Option<u32> {
        self.get(tag).and_then(|e| e.uint(0))
    }

    pub fn set(&mut self, tag: u16, entry: Entry) {
        self.entries.insert(tag, entry);
    }

    /// This IFD and every SubIFD below it, depth first.
    pub fn walk(&self) -> Vec<&Ifd> {
        let mut out = vec![self];
        for s in &self.sub_ifds {
            out.extend(s.walk());
        }
        out
    }
}

/// A parsed TIFF file: its top-level IFD chain.
#[derive(Clone, Debug)]
pub struct Tiff {
    pub little_endian: bool,
    pub ifds: Vec<Ifd>,
}

/// Guards against malicious files that loop or nest without end.
const MAX_IFDS: usize = 64;
const MAX_DEPTH: usize = 4;
const MAX_ENTRIES: usize = 4096;

struct Reader<'a> {
    buf: &'a [u8],
    le: bool,
    seen: usize,
    /// Value bytes still allowed to be copied out of `buf`. Entries may
    /// point at overlapping data, so without a budget a small file could
    /// make the reader copy the same megabytes thousands of times.
    budget: usize,
}

impl<'a> Reader<'a> {
    fn slice(&self, off: usize, len: usize) -> Result<&'a [u8], Error> {
        off.checked_add(len)
            .and_then(|end| self.buf.get(off..end))
            .ok_or_else(|| Error::Malformed(format!("offset {off}+{len} past end of file")))
    }

    fn u16(&self, off: usize) -> Result<u16, Error> {
        let b = self.slice(off, 2)?;
        Ok(if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }

    fn u32(&self, off: usize) -> Result<u32, Error> {
        let b = self.slice(off, 4)?;
        let a = [b[0], b[1], b[2], b[3]];
        Ok(if self.le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        })
    }

    fn ifd(&mut self, off: usize, depth: usize) -> Result<(Ifd, u32), Error> {
        self.seen += 1;
        if self.seen > MAX_IFDS || depth > MAX_DEPTH {
            return Err(Error::Malformed(
                "too many or too deeply nested IFDs".into(),
            ));
        }
        let n = self.u16(off)? as usize;
        if n > MAX_ENTRIES {
            return Err(Error::Malformed(format!("IFD with {n} entries")));
        }
        let mut ifd = Ifd::default();
        for i in 0..n {
            let e = off + 2 + i * 12;
            let tag = self.u16(e)?;
            let typ = self.u16(e + 2)?;
            let count = self.u32(e + 4)?;
            let Some(size) = type_size(typ) else {
                continue; // Unknown type: the spec says skip the entry.
            };
            let len = size
                .checked_mul(count as usize)
                .ok_or_else(|| Error::Malformed("entry size overflows".into()))?;
            let data = if len <= 4 {
                self.slice(e + 8, len)?
            } else {
                self.slice(self.u32(e + 8)? as usize, len)?
            };
            self.budget = self
                .budget
                .checked_sub(data.len())
                .ok_or_else(|| Error::Malformed("tag values larger than the file".into()))?;
            ifd.entries.insert(
                tag,
                Entry {
                    typ,
                    count,
                    data: data.to_vec(),
                    little_endian: self.le,
                    position: Some(e),
                },
            );
        }
        let next = self.u32(off + 2 + n * 12)?;

        if let Some(subs) = ifd.get(tag::SUB_IFDS).and_then(Entry::uints) {
            for s in subs {
                ifd.sub_ifds.push(self.ifd(s as usize, depth + 1)?.0);
            }
        }
        if let Some(exif) = ifd.uint(tag::EXIF_IFD) {
            ifd.exif = Some(Box::new(self.ifd(exif as usize, depth + 1)?.0));
        }
        Ok((ifd, next))
    }
}

impl Tiff {
    /// Parses the IFD structure of a TIFF file. Image data is left in place.
    pub fn parse(buf: &[u8]) -> Result<Tiff, Error> {
        let le = match buf.get(0..2) {
            Some(b"II") => true,
            Some(b"MM") => false,
            _ => return Err(Error::NotTiff),
        };
        let mut r = Reader {
            buf,
            le,
            seen: 0,
            budget: buf.len(),
        };
        if r.u16(2)? != 42 {
            return Err(Error::NotTiff);
        }
        let mut ifds = Vec::new();
        let mut next = r.u32(4)?;
        while next != 0 {
            let (ifd, n) = r.ifd(next as usize, 0)?;
            ifds.push(ifd);
            next = n;
        }
        if ifds.is_empty() {
            return Err(Error::Malformed("no IFDs".into()));
        }
        Ok(Tiff {
            little_endian: le,
            ifds,
        })
    }
}

/// Writes a little-endian TIFF with one IFD (plus an optional EXIF IFD) and
/// one strip-organised, uncompressed image.
///
/// `ifd0` must not contain the strip or EXIF pointer tags; they are filled in
/// here once the layout is known.
pub fn write_single_image(
    mut ifd0: Ifd,
    exif: Option<Ifd>,
    image: &[u8],
    rows: u32,
    row_bytes: usize,
) -> Vec<u8> {
    // Strips of roughly 1MB: small enough for every reader, few enough that
    // the offset tables stay short.
    let rows_per_strip = ((1 << 20) / row_bytes.max(1)).clamp(1, rows.max(1) as usize) as u32;
    let strips = rows.div_ceil(rows_per_strip).max(1) as usize;
    let mut chunks = Vec::with_capacity(strips);
    for s in 0..strips {
        let r0 = s as u32 * rows_per_strip;
        let r1 = (r0 + rows_per_strip).min(rows);
        let (b0, b1) = (r0 as usize * row_bytes, r1 as usize * row_bytes);
        chunks.push(&image[b0.min(image.len())..b1.min(image.len())]);
    }
    ifd0.set(tag::ROWS_PER_STRIP, Entry::longs(&[rows_per_strip]));
    write_chunked(
        ifd0,
        exif,
        tag::STRIP_OFFSETS,
        tag::STRIP_BYTE_COUNTS,
        &chunks,
    )
}

/// Writes a little-endian TIFF with one IFD (plus an optional EXIF IFD) and
/// one tiled image. `tiles` are already encoded, in row-major tile order.
///
/// `ifd0` must not contain the tile or EXIF pointer tags; they are filled in
/// here once the layout is known.
pub fn write_tiled_image(
    mut ifd0: Ifd,
    exif: Option<Ifd>,
    tiles: &[Vec<u8>],
    tile_width: u32,
    tile_length: u32,
) -> Vec<u8> {
    ifd0.set(tag::TILE_WIDTH, Entry::longs(&[tile_width]));
    ifd0.set(tag::TILE_LENGTH, Entry::longs(&[tile_length]));
    let chunks: Vec<&[u8]> = tiles.iter().map(Vec::as_slice).collect();
    write_chunked(
        ifd0,
        exif,
        tag::TILE_OFFSETS,
        tag::TILE_BYTE_COUNTS,
        &chunks,
    )
}

/// Lays out IFD0, the EXIF IFD and the image's strips or tiles, each chunk
/// starting on an even offset, and fills in the offset and count tags.
fn write_chunked(
    mut ifd0: Ifd,
    exif: Option<Ifd>,
    offsets_tag: u16,
    counts_tag: u16,
    chunks: &[&[u8]],
) -> Vec<u8> {
    let counts: Vec<u32> = chunks.iter().map(|c| c.len() as u32).collect();
    ifd0.set(counts_tag, Entry::longs(&counts));
    // Placeholders of the right size, so the layout below is final.
    ifd0.set(offsets_tag, Entry::longs(&vec![0; chunks.len()]));
    if exif.is_some() {
        ifd0.set(tag::EXIF_IFD, Entry::new(ty::IFD, 1, vec![0; 4]));
    }

    let ifd0_off = 8usize;
    let ifd0_len = ifd_len(&ifd0);
    let exif_off = align(ifd0_off + ifd0_len);
    let exif_len = exif.as_ref().map_or(0, ifd_len);
    let image_off = align16(exif_off + exif_len);

    let mut offsets = Vec::with_capacity(chunks.len());
    let mut end = image_off;
    for c in chunks {
        offsets.push(end as u32);
        end = align(end + c.len());
    }
    ifd0.set(offsets_tag, Entry::longs(&offsets));
    if exif.is_some() {
        ifd0.set(
            tag::EXIF_IFD,
            Entry::new(ty::IFD, 1, (exif_off as u32).to_le_bytes().to_vec()),
        );
    }

    let mut out = Vec::with_capacity(end);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd0_off as u32).to_le_bytes());
    write_ifd(&mut out, &ifd0, ifd0_off);
    out.resize(exif_off, 0);
    if let Some(exif) = &exif {
        write_ifd(&mut out, exif, exif_off);
    }
    for (c, &o) in chunks.iter().zip(&offsets) {
        out.resize(o as usize, 0);
        out.extend_from_slice(c);
    }
    out.resize(end, 0);
    out
}

fn align(x: usize) -> usize {
    (x + 1) & !1
}

fn align16(x: usize) -> usize {
    (x + 15) & !15
}

/// Bytes an IFD takes: directory plus out-of-line values.
fn ifd_len(ifd: &Ifd) -> usize {
    let dir = 2 + ifd.entries.len() * 12 + 4;
    let extra: usize = ifd
        .entries
        .values()
        .filter(|e| e.data.len() > 4)
        .map(|e| align(e.data.len()))
        .sum();
    dir + extra
}

fn write_ifd(out: &mut Vec<u8>, ifd: &Ifd, at: usize) {
    debug_assert_eq!(out.len(), at);
    let mut extra_off = at + 2 + ifd.entries.len() * 12 + 4;
    let mut extra = Vec::new();
    out.extend_from_slice(&(ifd.entries.len() as u16).to_le_bytes());
    // BTreeMap iterates in ascending tag order, as TIFF requires.
    for (&tag, e) in &ifd.entries {
        let e = e.to_little_endian();
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&e.typ.to_le_bytes());
        out.extend_from_slice(&e.count.to_le_bytes());
        if e.data.len() <= 4 {
            let mut v = e.data.clone();
            v.resize(4, 0);
            out.extend_from_slice(&v);
        } else {
            out.extend_from_slice(&(extra_off as u32).to_le_bytes());
            extra.extend_from_slice(&e.data);
            if e.data.len() % 2 == 1 {
                extra.push(0);
            }
            extra_off += align(e.data.len());
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // No next IFD.
    out.extend_from_slice(&extra);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_entries_exif_and_image() {
        let mut ifd0 = Ifd::default();
        ifd0.set(tag::IMAGE_WIDTH, Entry::longs(&[3]));
        ifd0.set(tag::IMAGE_LENGTH, Entry::longs(&[2]));
        ifd0.set(tag::MAKE, Entry::ascii("RICOH IMAGING COMPANY, LTD."));
        ifd0.set(tag::BASELINE_EXPOSURE, Entry::srationals(&[-0.5]));
        let mut exif = Ifd::default();
        exif.set(33434, Entry::rationals(&[1.0 / 250.0]));
        let image: Vec<u8> = (0..12).collect();

        let bytes = write_single_image(ifd0, Some(exif), &image, 2, 6);
        let t = Tiff::parse(&bytes).unwrap();
        let ifd = &t.ifds[0];
        assert_eq!(ifd.uint(tag::IMAGE_WIDTH), Some(3));
        assert_eq!(
            ifd.get(tag::MAKE).unwrap().string().unwrap(),
            "RICOH IMAGING COMPANY, LTD."
        );
        assert_eq!(
            ifd.get(tag::BASELINE_EXPOSURE).unwrap().float(0),
            Some(-0.5)
        );
        let exp = ifd
            .exif
            .as_ref()
            .unwrap()
            .get(33434)
            .unwrap()
            .float(0)
            .unwrap();
        assert!((exp - 0.004).abs() < 1e-9);
        let off = ifd.uint(tag::STRIP_OFFSETS).unwrap() as usize;
        assert_eq!(&bytes[off..off + 12], &image[..]);
    }

    #[test]
    fn writes_tiles_on_even_offsets() {
        let mut ifd0 = Ifd::default();
        ifd0.set(tag::IMAGE_WIDTH, Entry::longs(&[20]));
        ifd0.set(tag::IMAGE_LENGTH, Entry::longs(&[16]));
        let tiles = vec![vec![1u8; 5], vec![2u8; 8], vec![3u8; 1]];
        let bytes = write_tiled_image(ifd0, None, &tiles, 16, 16);
        let ifd = &Tiff::parse(&bytes).unwrap().ifds[0];
        assert_eq!(ifd.uint(tag::TILE_WIDTH), Some(16));
        assert_eq!(ifd.uint(tag::TILE_LENGTH), Some(16));
        assert!(ifd.get(tag::STRIP_OFFSETS).is_none());
        let offs = ifd.get(tag::TILE_OFFSETS).unwrap().uints().unwrap();
        let lens = ifd.get(tag::TILE_BYTE_COUNTS).unwrap().uints().unwrap();
        assert_eq!(lens, vec![5, 8, 1]);
        for ((o, l), t) in offs.iter().zip(&lens).zip(&tiles) {
            assert_eq!(o % 2, 0);
            assert_eq!(&bytes[*o as usize..(o + l) as usize], &t[..]);
        }
    }

    #[test]
    fn swaps_big_endian_values() {
        let e = Entry {
            typ: ty::RATIONAL,
            count: 1,
            data: vec![0, 0, 0, 1, 0, 0, 0, 4],
            little_endian: false,
            position: None,
        };
        assert_eq!(e.float(0), Some(0.25));
        let le = e.to_little_endian();
        assert_eq!(le.data, vec![1, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(le.float(0), Some(0.25));
    }

    #[test]
    fn rejects_garbage_and_truncation() {
        assert!(matches!(Tiff::parse(b"hello"), Err(Error::NotTiff)));
        assert!(Tiff::parse(b"II\x2a\x00\xff\x00\x00\x00").is_err());
    }

    #[test]
    fn caps_copies_of_overlapping_values() {
        // 100 entries that all point at the same 1000-byte region.
        let mut f = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        f.extend(100u16.to_le_bytes());
        let data_off = 8 + 2 + 100 * 12 + 4;
        for t in 0..100u16 {
            f.extend((1000 + t).to_le_bytes());
            f.extend(ty::UNDEFINED.to_le_bytes());
            f.extend(1000u32.to_le_bytes());
            f.extend((data_off as u32).to_le_bytes());
        }
        f.extend(0u32.to_le_bytes());
        f.resize(data_off + 1000, 0);
        assert!(matches!(Tiff::parse(&f), Err(Error::Malformed(_))));
    }
}
