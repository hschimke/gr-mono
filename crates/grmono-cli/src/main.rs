//! `grmono`: convert colour Ricoh GR IV DNGs into monochrome DNGs.
//!
//! Takes files and folders. A folder means every `.dng` at its top level
//! (not subfolders). Keeps going past a bad file, skips inputs that are
//! already monochrome (such as its own earlier outputs), never touches the
//! originals, and exits non-zero if any file failed.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use grmono::{Compression, Error, Filter, Mode, Options, Precision, Weights};

#[derive(Parser, Debug)]
#[command(
    name = "grmono",
    version,
    about = "Convert colour Ricoh GR IV DNGs into linear monochrome DNGs, without demosaicing",
    long_about = "Convert colour Ricoh GR IV DNGs into linear monochrome DNGs, without \
demosaicing, to preview how a GR IV Monochrome would render your shots.\n\n\
Each INPUT is a DNG file or a folder; for a folder, every .dng at its top level is \
converted (subfolders are not searched). Outputs are named \
<stem>_mono-<mode>[-<filter>].dng and written next to the input unless --out-dir is given. \
Originals are never modified."
)]
struct Cli {
    /// DNG files or folders to convert.
    #[arg(required = true, value_name = "INPUT")]
    inputs: Vec<PathBuf>,

    /// Settings that did best across the sample shots: best = pixel-local,
    /// no filter (sharp, full size, no grid: the safe pick for most shots);
    /// day = pixel-local with the red filter (darker blue skies, brighter
    /// clouds); night = merge4, no filter (four photosites per pixel halve
    /// high-ISO noise, with no grid around lights). --mode, --filter and
    /// --weights override the preset's choices.
    #[arg(long, value_enum)]
    preset: Option<PresetArg>,

    /// Conversion mode: merge4 = one pixel per 2×2 block (clean, quarter
    /// size); pixel = one pixel per photosite (full size, filter grid on
    /// saturated colours); pixel-local = one pixel per photosite with
    /// local gains (full size, no grid; neighbours set each site's gain);
    /// pixel-edge = experimental, like pixel-local but its colour follows
    /// hue edges, and weak sites take a value from their neighbours;
    /// pixel-mdl = experimental, refines pixel-edge with 2D linear-predictive
    /// MDL compressibility; pixel-photon = experimental, refines pixel-edge
    /// with Gamma–Poisson photon-thinning in estimated electron counts;
    /// pixel-hdr = experimental, pixel-edge with partially clipped highlight
    /// recovery from unclipped companion channels.
    /// [default: merge4, or the preset's]
    #[arg(long, value_enum)]
    mode: Option<ModeArg>,

    /// Colour filter to emulate. [default: none, or the preset's]
    #[arg(long, value_enum)]
    filter: Option<FilterArg>,

    /// Custom red, green and blue channel weights, e.g. 1,0.3,0.1.
    /// Overrides --filter.
    #[arg(long, value_name = "R,G,B", value_parser = parse_weights)]
    weights: Option<Weights>,

    /// Where to write outputs [default: next to each input].
    #[arg(long, value_name = "DIR")]
    out_dir: Option<PathBuf>,

    /// Replace existing outputs instead of skipping them.
    #[arg(long)]
    overwrite: bool,

    /// Store pixels uncompressed instead of with lossless JPEG. Lossless
    /// JPEG, as the camera uses, is the default: files about 30% smaller,
    /// with identical values.
    #[arg(long)]
    uncompressed: bool,

    /// Lossless JPEG output. The default now; kept so older scripts still run.
    #[arg(long, hide = true, conflicts_with = "uncompressed")]
    compress: bool,

    /// How finely values are stored: full = the finest 16 bits allow;
    /// sensor = one step per camera level (finer under a filter), far
    /// below the sensor's noise, for smaller files.
    #[arg(long, value_enum, default_value = "full")]
    precision: PrecisionArg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PrecisionArg {
    Full,
    Sensor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PresetArg {
    Best,
    Day,
    Night,
}

impl PresetArg {
    /// The mode and filter each preset stands for.
    fn settings(self) -> (ModeArg, FilterArg) {
        match self {
            PresetArg::Best => (ModeArg::PixelLocal, FilterArg::None),
            PresetArg::Day => (ModeArg::PixelLocal, FilterArg::Red),
            PresetArg::Night => (ModeArg::Merge4, FilterArg::None),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Merge4,
    Pixel,
    PixelLocal,
    PixelEdge,
    PixelMdl,
    PixelPhoton,
    PixelHdr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum FilterArg {
    None,
    Red,
}

fn parse_weights(s: &str) -> Result<Weights, String> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("expected three numbers like 1,0.3,0.1: {e}"))?;
    let [r, g, b] = parts[..] else {
        return Err(format!("expected three numbers, got {}", parts.len()));
    };
    if parts.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("weights must be zero or more".into());
    }
    if r + g + b <= 0.0 {
        return Err("at least one weight must be above zero".into());
    }
    Ok(Weights { r, g, b })
}

/// The settings, plus the suffix they give output names.
struct Plan {
    options: Options,
    suffix: String,
    out_dir: Option<PathBuf>,
    overwrite: bool,
}

impl Plan {
    fn from(cli: &Cli) -> Plan {
        let (preset_mode, preset_filter) = cli
            .preset
            .map_or((ModeArg::Merge4, FilterArg::None), PresetArg::settings);
        let mode = match cli.mode.unwrap_or(preset_mode) {
            ModeArg::Merge4 => Mode::Merge4,
            ModeArg::Pixel => Mode::Pixel,
            ModeArg::PixelLocal => Mode::PixelLocal,
            ModeArg::PixelEdge => Mode::PixelEdge,
            ModeArg::PixelMdl => Mode::PixelMdl,
            ModeArg::PixelPhoton => Mode::PixelPhoton,
            ModeArg::PixelHdr => Mode::PixelHdr,
        };
        let filter = match cli.filter.unwrap_or(preset_filter) {
            FilterArg::None => Filter::None,
            FilterArg::Red => Filter::Red,
        };
        let (weights, filter_name) = match cli.weights {
            Some(w) => (w, Some(format!("w{}_{}_{}", w.r, w.g, w.b))),
            None if filter == Filter::None => (Weights::NONE, None),
            None => (filter.weights(), Some(filter.name().to_string())),
        };
        let mut suffix = format!("_mono-{}", mode.name());
        if let Some(f) = filter_name {
            suffix.push('-');
            suffix.push_str(&f);
        }
        Plan {
            options: Options {
                mode,
                weights,
                compression: if cli.uncompressed {
                    Compression::None
                } else {
                    Compression::LosslessJpeg
                },
                precision: match cli.precision {
                    PrecisionArg::Full => Precision::Full,
                    PrecisionArg::Sensor => Precision::Sensor,
                },
            },
            suffix,
            out_dir: cli.out_dir.clone(),
            overwrite: cli.overwrite,
        }
    }

    fn output_for(&self, input: &Path) -> PathBuf {
        let stem = input.file_stem().unwrap_or_default().to_string_lossy();
        let name = format!("{stem}{}.dng", self.suffix);
        match &self.out_dir {
            Some(d) => d.join(name),
            None => input.with_file_name(name),
        }
    }
}

fn is_dng(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("dng"))
}

/// Raw formats other than DNG, which grmono can't read: a folder scan notes
/// them instead of passing over them in silence.
const RAW_EXTENSIONS: &[&str] = &[
    "3fr", "arw", "cr2", "cr3", "crw", "dcr", "erf", "fff", "iiq", "k25", "kdc", "mef", "mos",
    "mrw", "nef", "nrw", "orf", "pef", "raf", "raw", "rw2", "rwl", "sr2", "srf", "srw", "x3f",
];

/// The upper-cased extension of a raw file that isn't DNG, if it is one.
fn non_dng_raw(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?;
    RAW_EXTENSIONS
        .iter()
        .any(|r| ext.eq_ignore_ascii_case(r))
        .then(|| ext.to_ascii_uppercase())
}

/// What to tell the user about a folder's raw files that aren't DNG.
fn non_dng_note(dir: &Path, exts: &[String]) -> String {
    let mut kinds = exts.to_vec();
    kinds.sort();
    kinds.dedup();
    let n = exts.len();
    format!(
        "{}: {n} raw file{} not in DNG format left alone ({}); convert {} to DNG first, \
         for example with Adobe DNG Converter",
        dir.display(),
        if n == 1 { "" } else { "s" },
        kinds.join(", "),
        if n == 1 { "it" } else { "them" },
    )
}

/// Expands folders into their top-level DNGs, sorted by name. Each folder
/// that also holds raw files in other formats adds a note.
fn collect(
    inputs: &[PathBuf],
    errors: &mut Vec<(PathBuf, String)>,
    notes: &mut Vec<String>,
) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            match fs::read_dir(input) {
                Ok(entries) => {
                    let all: Vec<PathBuf> = entries
                        .filter_map(Result::ok)
                        .map(|e| e.path())
                        .filter(|p| p.is_file())
                        .collect();
                    let others: Vec<String> = all.iter().filter_map(|p| non_dng_raw(p)).collect();
                    if !others.is_empty() {
                        notes.push(non_dng_note(input, &others));
                    }
                    let mut found: Vec<PathBuf> = all.into_iter().filter(|p| is_dng(p)).collect();
                    found.sort();
                    files.extend(found);
                }
                Err(e) => errors.push((input.clone(), format!("cannot read folder: {e}"))),
            }
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            errors.push((input.clone(), "no such file or folder".into()));
        }
    }
    files
}

enum Outcome {
    Converted {
        output: PathBuf,
        warnings: Vec<String>,
    },
    Skipped(String),
}

fn convert_one(
    input: &Path,
    plan: &Plan,
    claimed: &mut HashSet<PathBuf>,
) -> Result<Outcome, String> {
    let output = plan.output_for(input);
    if !claimed.insert(output.clone()) {
        return Err(format!(
            "another input in this run also writes {}",
            output.display()
        ));
    }
    if same_file(input, &output) {
        return Err("output would overwrite the input".into());
    }
    if output.exists() && !plan.overwrite {
        return Ok(Outcome::Skipped(format!(
            "{} exists (use --overwrite to replace it)",
            output.display()
        )));
    }

    let bytes = fs::read(input).map_err(|e| format!("cannot read: {e}"))?;
    // A decoder bug on one file must not end a whole batch.
    let result = std::panic::catch_unwind(|| grmono::convert(&bytes, &plan.options))
        .map_err(|_| "internal error while converting (please report this file)".to_string())?;
    let converted = match result {
        Ok(c) => c,
        Err(Error::AlreadyMonochrome) => {
            return Ok(Outcome::Skipped("already a monochrome DNG".into()))
        }
        Err(Error::NotTiff) if non_dng_raw(input).is_none() => {
            return Err(Error::NotTiff.to_string())
        }
        Err(Error::NotDng | Error::NotTiff) => {
            return Err(
                "not a DNG file; convert it to DNG first, for example with Adobe DNG Converter"
                    .into(),
            )
        }
        Err(e) => return Err(e.to_string()),
    };

    write_atomically(&output, &converted.dng)
        .map_err(|e| format!("cannot write {}: {e}", output.display()))?;
    Ok(Outcome::Converted {
        output,
        warnings: converted.warnings.iter().map(ToString::to_string).collect(),
    })
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Writes to a temporary file beside the target, then renames it into
/// place, so an interrupted run never leaves a truncated DNG behind.
///
/// The temporary file is created with `create_new` (O_EXCL), which refuses
/// any existing path, symlinks included, so a planted link can't redirect
/// the write.
fn write_atomically(path: &Path, data: &[u8]) -> io::Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let (tmp, mut file) = (0..100)
        .find_map(|attempt| {
            let tmp = path.with_file_name(format!(".{name}.{}-{attempt}.tmp", std::process::id()));
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
            {
                Ok(f) => Some(Ok((tmp, f))),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => None,
                Err(e) => Some(Err(e)),
            }
        })
        .unwrap_or_else(|| {
            Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "no free temporary file name",
            ))
        })?;
    let result = file
        .write_all(data)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let plan = Plan::from(&cli);

    if plan.options.mode == Mode::Pixel && plan.options.weights != Weights::NONE {
        eprintln!(
            "warning: a filter in pixel mode turns every tone into a grid of dots: \
             the weaker colours' sites go nearly black.\n\
             warning: use --mode merge4 or --mode pixel-local for a clean filtered preview."
        );
    }
    if let Some(dir) = &plan.out_dir {
        if let Err(e) = fs::create_dir_all(dir) {
            eprintln!("error: cannot create {}: {e}", dir.display());
            return ExitCode::FAILURE;
        }
    }

    let mut failures = Vec::new();
    let mut notes = Vec::new();
    let files = collect(&cli.inputs, &mut failures, &mut notes);
    for (path, msg) in &failures {
        eprintln!("error: {}: {msg}", path.display());
    }
    for note in &notes {
        eprintln!("note: {note}");
    }
    let (mut converted, mut skipped) = (0, 0);
    let mut claimed = HashSet::new();
    for input in &files {
        match convert_one(input, &plan, &mut claimed) {
            Ok(Outcome::Converted { output, warnings }) => {
                converted += 1;
                println!("{} → {}", input.display(), output.display());
                for w in warnings {
                    eprintln!("warning: {}: {w}", input.display());
                }
            }
            Ok(Outcome::Skipped(why)) => {
                skipped += 1;
                println!("skipped {}: {why}", input.display());
            }
            Err(msg) => {
                eprintln!("error: {}: {msg}", input.display());
                failures.push((input.clone(), msg));
            }
        }
    }

    println!(
        "{converted} converted, {skipped} skipped, {} failed",
        failures.len()
    );
    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(args: &[&str]) -> Plan {
        let mut argv = vec!["grmono"];
        argv.extend(args);
        argv.push("x.dng");
        Plan::from(&Cli::parse_from(argv))
    }

    #[test]
    fn names_outputs_by_mode_and_filter() {
        let input = Path::new("/photos/R0001234.DNG");
        let name = |args: &[&str]| plan(args).output_for(input);
        assert_eq!(name(&[]), Path::new("/photos/R0001234_mono-merge4.dng"));
        assert_eq!(
            name(&["--mode", "pixel"]),
            Path::new("/photos/R0001234_mono-pixel.dng")
        );
        assert_eq!(
            name(&["--mode", "pixel-local", "--filter", "red"]),
            Path::new("/photos/R0001234_mono-pixel-local-red.dng")
        );
        assert_eq!(
            name(&["--mode", "pixel-edge"]),
            Path::new("/photos/R0001234_mono-pixel-edge.dng")
        );
        assert_eq!(
            name(&["--mode", "pixel-mdl"]),
            Path::new("/photos/R0001234_mono-pixel-mdl.dng")
        );
        assert_eq!(
            name(&["--mode", "pixel-photon"]),
            Path::new("/photos/R0001234_mono-pixel-photon.dng")
        );
        assert_eq!(
            name(&["--mode", "pixel-hdr"]),
            Path::new("/photos/R0001234_mono-pixel-hdr.dng")
        );
        assert_eq!(
            name(&["--filter", "red"]),
            Path::new("/photos/R0001234_mono-merge4-red.dng")
        );
        assert_eq!(
            name(&["--filter", "red", "--weights", "1,0.3,0.05"]),
            Path::new("/photos/R0001234_mono-merge4-w1_0.3_0.05.dng")
        );
        assert_eq!(
            name(&["--out-dir", "/out"]),
            Path::new("/out/R0001234_mono-merge4.dng")
        );
    }

    #[test]
    fn presets_pick_mode_and_filter() {
        let input = Path::new("/photos/R0001234.DNG");
        let name = |args: &[&str]| plan(args).output_for(input);
        assert_eq!(
            name(&["--preset", "best"]),
            Path::new("/photos/R0001234_mono-pixel-local.dng")
        );
        assert_eq!(
            name(&["--preset", "day"]),
            Path::new("/photos/R0001234_mono-pixel-local-red.dng")
        );
        assert_eq!(plan(&["--preset", "day"]).options.weights, Weights::RED);
        assert_eq!(
            name(&["--preset", "night"]),
            Path::new("/photos/R0001234_mono-merge4.dng")
        );
        assert_eq!(plan(&["--preset", "night"]).options.weights, Weights::NONE);
    }

    #[test]
    fn explicit_flags_override_the_preset() {
        let input = Path::new("/photos/R0001234.DNG");
        let name = |args: &[&str]| plan(args).output_for(input);
        assert_eq!(
            name(&["--preset", "day", "--filter", "none"]),
            Path::new("/photos/R0001234_mono-pixel-local.dng")
        );
        assert_eq!(
            name(&["--preset", "night", "--mode", "pixel-local"]),
            Path::new("/photos/R0001234_mono-pixel-local.dng")
        );
        assert_eq!(
            name(&["--preset", "day", "--mode", "merge4"]),
            Path::new("/photos/R0001234_mono-merge4-red.dng")
        );
        assert_eq!(
            name(&["--preset", "day", "--weights", "1,0.5,0"]),
            Path::new("/photos/R0001234_mono-pixel-local-w1_0.5_0.dng")
        );
    }

    #[test]
    fn full_precision_is_the_default_and_sensor_keeps_the_name() {
        let input = Path::new("/photos/R0001234.DNG");
        assert_eq!(plan(&[]).options.precision, Precision::Full);
        let p = plan(&["--precision", "sensor"]);
        assert_eq!(p.options.precision, Precision::Sensor);
        assert_eq!(p.output_for(input), plan(&[]).output_for(input));
    }

    #[test]
    fn lossless_jpeg_is_the_default_and_keeps_the_name() {
        let p = plan(&[]);
        assert_eq!(p.options.compression, Compression::LosslessJpeg);
        assert_eq!(
            plan(&["--compress"]).options.compression,
            Compression::LosslessJpeg
        );
        assert_eq!(
            plan(&["--uncompressed"]).options.compression,
            Compression::None
        );
        assert_eq!(
            plan(&["--uncompressed"]).output_for(Path::new("/p/R1.DNG")),
            Path::new("/p/R1_mono-merge4.dng")
        );
        assert_eq!(
            p.output_for(Path::new("/p/R1.DNG")),
            Path::new("/p/R1_mono-merge4.dng")
        );
    }

    #[test]
    fn weights_override_the_filter() {
        let p = plan(&["--filter", "red", "--weights", "0.5,1,2"]);
        assert_eq!(
            p.options.weights,
            Weights {
                r: 0.5,
                g: 1.0,
                b: 2.0
            }
        );
        assert_eq!(plan(&["--filter", "red"]).options.weights, Weights::RED);
    }

    #[cfg(unix)]
    #[test]
    fn temp_files_never_follow_planted_symlinks() {
        let dir = std::env::temp_dir().join(format!("grmono-symlink-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let victim = dir.join("victim");
        fs::write(&victim, b"keep me").unwrap();
        let out = dir.join("out.dng");
        let planted = dir.join(format!(".out.dng.{}-0.tmp", std::process::id()));
        std::os::unix::fs::symlink(&victim, &planted).unwrap();

        write_atomically(&out, b"new").unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"keep me");
        assert_eq!(fs::read(&out).unwrap(), b"new");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_bad_weights() {
        assert!(parse_weights("1,2").is_err());
        assert!(parse_weights("1,2,3,4").is_err());
        assert!(parse_weights("1,x,3").is_err());
        assert!(parse_weights("-1,1,1").is_err());
        assert!(parse_weights("0,0,0").is_err());
        assert!(parse_weights(" 1, 0.5 ,0").is_ok());
    }
}
