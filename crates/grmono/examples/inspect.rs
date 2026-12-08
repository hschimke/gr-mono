//! Design step 0: print what the design needs to know about real DNGs.
//!
//!     cargo run -p grmono --example inspect -- R0001234.DNG [more.DNG ...]
//!
//! For each file: compression, bit depth, LinearizationTable, ActiveArea
//! and whether its offset is odd, black levels per position, WhiteLevel,
//! AsShotNeutral, BaselineExposure, Orientation, and the opcodes in lists
//! 1, 2 and 3.

use grmono::opcodes;
use grmono::tiff::{tag, Entry, Ifd, Tiff};

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: inspect <file.dng>...");
        std::process::exit(2);
    }
    for path in paths {
        println!("== {path}");
        match std::fs::read(&path) {
            Ok(bytes) => {
                if let Err(e) = inspect(&bytes) {
                    println!("  error: {e}");
                }
            }
            Err(e) => println!("  cannot read: {e}"),
        }
    }
}

fn show(e: Option<&Entry>) -> String {
    match e {
        None => "-".into(),
        Some(e) => e
            .string()
            .or_else(|| {
                e.floats().map(|v| {
                    let s: Vec<String> = v
                        .iter()
                        .take(12)
                        .map(|x| {
                            format!("{x:.6}")
                                .trim_end_matches('0')
                                .trim_end_matches('.')
                                .to_string()
                        })
                        .collect();
                    let more = if v.len() > 12 {
                        format!(" … ({} values)", v.len())
                    } else {
                        String::new()
                    };
                    s.join(", ") + &more
                })
            })
            .unwrap_or_else(|| format!("<{} bytes>", e.data.len())),
    }
}

fn inspect(bytes: &[u8]) -> Result<(), grmono::Error> {
    let tiff = Tiff::parse(bytes)?;
    let ifd0 = &tiff.ifds[0];
    let order = if tiff.little_endian { "little" } else { "big" };
    println!("  byte order:        {order}-endian");
    for t in [
        tag::MAKE,
        tag::MODEL,
        tag::UNIQUE_CAMERA_MODEL,
        tag::DNG_VERSION,
    ] {
        println!("  {:<18} {}", name(t), show(ifd0.get(t)));
    }
    println!(
        "  {:<18} {}",
        "Orientation",
        show(ifd0.get(tag::ORIENTATION))
    );
    println!(
        "  {:<18} {}",
        "BaselineExposure",
        show(ifd0.get(tag::BASELINE_EXPOSURE))
    );
    println!(
        "  {:<18} {}",
        "AsShotNeutral",
        show(ifd0.get(tag::AS_SHOT_NEUTRAL))
    );
    println!(
        "  {:<18} {}",
        "AsShotWhiteXY",
        show(ifd0.get(tag::AS_SHOT_WHITE_XY))
    );

    for (i, ifd) in tiff.ifds.iter().flat_map(Ifd::walk).enumerate() {
        let kind = match (
            ifd.uint(tag::NEW_SUBFILE_TYPE).unwrap_or(0),
            ifd.uint(tag::PHOTOMETRIC),
        ) {
            (0, Some(32803)) => "RAW (CFA)",
            (0, Some(34892)) => "RAW (LinearRaw)",
            (1, _) => "preview",
            _ => "other",
        };
        println!(
            "  image {i}: {kind}, {}×{}, photometric {}",
            show(ifd.get(tag::IMAGE_WIDTH)),
            show(ifd.get(tag::IMAGE_LENGTH)),
            show(ifd.get(tag::PHOTOMETRIC))
        );
        if !kind.starts_with("RAW") {
            continue;
        }
        let compression = ifd.uint(tag::COMPRESSION).unwrap_or(1);
        let cname = match compression {
            1 => "uncompressed (native decoder)",
            7 => "lossless JPEG (needs rawler)",
            34892 => "lossy JPEG (needs rawler)",
            52546 => "JPEG XL (needs rawler)",
            _ => "unknown",
        };
        println!("    Compression        {compression}: {cname}");
        println!(
            "    BitsPerSample      {}",
            show(ifd.get(tag::BITS_PER_SAMPLE))
        );
        println!(
            "    Strips/tiles       {}",
            if ifd.get(tag::TILE_OFFSETS).is_some() {
                "tiles"
            } else {
                "strips"
            }
        );
        println!("    CFAPattern         {}", show(ifd.get(tag::CFA_PATTERN)));
        println!(
            "    CFAPlaneColor      {}",
            show(ifd.get(tag::CFA_PLANE_COLOR))
        );
        println!(
            "    LinearizationTable {}",
            show(ifd.get(tag::LINEARIZATION_TABLE))
        );
        let aa = ifd.get(tag::ACTIVE_AREA).and_then(Entry::uints);
        let odd = aa.as_ref().map(|a| (a[0] % 2 == 1, a[1] % 2 == 1));
        println!(
            "    ActiveArea         {}{}",
            show(ifd.get(tag::ACTIVE_AREA)),
            match odd {
                Some((false, false)) => "  (offset even)",
                Some(_) => "  (ODD offset)",
                None => "",
            }
        );
        println!(
            "    BlackLevelRepeatDim {}",
            show(ifd.get(tag::BLACK_LEVEL_REPEAT_DIM))
        );
        println!("    BlackLevel         {}", show(ifd.get(tag::BLACK_LEVEL)));
        println!(
            "    BlackLevelDeltaH/V {} / {}",
            show(ifd.get(tag::BLACK_LEVEL_DELTA_H)),
            show(ifd.get(tag::BLACK_LEVEL_DELTA_V))
        );
        println!("    WhiteLevel         {}", show(ifd.get(tag::WHITE_LEVEL)));
        println!(
            "    DefaultCropOrigin  {}",
            show(ifd.get(tag::DEFAULT_CROP_ORIGIN))
        );
        println!(
            "    DefaultCropSize    {}",
            show(ifd.get(tag::DEFAULT_CROP_SIZE))
        );
        for (n, t) in [
            (1, tag::OPCODE_LIST_1),
            (2, tag::OPCODE_LIST_2),
            (3, tag::OPCODE_LIST_3),
        ] {
            let list = match ifd.get(t) {
                None => "-".to_string(),
                Some(e) => match opcodes::parse_list(&e.data) {
                    Ok(ops) if ops.is_empty() => "(empty)".into(),
                    Ok(ops) => ops
                        .iter()
                        .map(|o| {
                            format!(
                                "{} ({} bytes{})",
                                opcodes::name(o.id),
                                o.params.len(),
                                if o.flags & 1 != 0 { ", optional" } else { "" }
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", "),
                    Err(e) => format!("unparsable: {e}"),
                },
            };
            println!("    OpcodeList{n}        {list}");
        }
    }
    Ok(())
}

fn name(t: u16) -> &'static str {
    match t {
        tag::MAKE => "Make",
        tag::MODEL => "Model",
        tag::UNIQUE_CAMERA_MODEL => "UniqueCameraModel",
        tag::DNG_VERSION => "DNGVersion",
        _ => "?",
    }
}
