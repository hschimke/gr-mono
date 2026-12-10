//! Runs the `grmono` binary on synthetic DNGs in a scratch folder.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use grmono::synth::SynthDng;

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn colour_dng() -> Vec<u8> {
    SynthDng::new(24, 20).fill(|_, _, _| 0.2).to_bytes()
}

fn grmono(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_grmono"))
        .args(args)
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn converts_a_folder_top_level_only_and_keeps_going_past_bad_files() {
    let dir = scratch("folder");
    let dng = colour_dng();
    fs::write(dir.join("R0001.dng"), &dng).unwrap();
    fs::write(dir.join("R0002.DNG"), &dng).unwrap();
    fs::write(dir.join("broken.dng"), b"not a dng").unwrap();
    fs::write(dir.join("notes.txt"), b"hello").unwrap();
    fs::create_dir(dir.join("sub")).unwrap();
    fs::write(dir.join("sub/R0003.dng"), &dng).unwrap();

    let out = grmono(&[dir.to_str().unwrap()]);
    let log = text(&out);
    assert!(!out.status.success(), "a failed file must fail the run");
    assert!(log.contains("2 converted, 0 skipped, 1 failed"), "{log}");
    assert!(log.contains("broken.dng"), "{log}");
    assert_eq!(
        names(&dir),
        [
            "R0001.dng",
            "R0001_mono-merge4.dng",
            "R0002.DNG",
            "R0002_mono-merge4.dng",
            "broken.dng",
            "notes.txt",
            "sub"
        ]
    );
    assert_eq!(names(&dir.join("sub")), ["R0003.dng"]);
    // Originals untouched.
    assert_eq!(fs::read(dir.join("R0001.dng")).unwrap(), dng);
}

#[test]
fn rerun_skips_existing_outputs_and_mono_inputs() {
    let dir = scratch("rerun");
    fs::write(dir.join("R0001.dng"), colour_dng()).unwrap();
    let d = dir.to_str().unwrap();
    assert!(grmono(&[d]).status.success());

    // Second run: R0001's output exists; the output itself is mono.
    let out = grmono(&[d]);
    let log = text(&out);
    assert!(out.status.success(), "{log}");
    assert!(log.contains("0 converted, 2 skipped, 0 failed"), "{log}");
    assert!(log.contains("already a monochrome DNG"), "{log}");
    assert!(log.contains("--overwrite"), "{log}");
}

#[test]
fn default_output_is_lossless_jpeg_that_reruns_skip() {
    let dir = scratch("compress");
    let input = dir.join("R0001.dng");
    fs::write(&input, colour_dng()).unwrap();

    let out = grmono(&[input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let output = dir.join("R0001_mono-merge4.dng");
    let bytes = fs::read(&output).unwrap();
    let ifd = grmono::tiff::Tiff::parse(&bytes).unwrap().ifds.remove(0);
    assert_eq!(ifd.uint(grmono::tiff::tag::COMPRESSION), Some(7));

    // --uncompressed opts out.
    let out = grmono(&["--uncompressed", "--overwrite", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let bytes = fs::read(&output).unwrap();
    let ifd = grmono::tiff::Tiff::parse(&bytes).unwrap().ifds.remove(0);
    assert_eq!(ifd.uint(grmono::tiff::tag::COMPRESSION), Some(1));

    // Compressed output is itself skipped as monochrome.
    let out = grmono(&["--overwrite", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    let out = grmono(&["--overwrite", output.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("already a monochrome DNG"),
        "{}",
        text(&out)
    );
}

#[test]
fn overwrite_replaces_outputs() {
    let dir = scratch("overwrite");
    let input = dir.join("R0001.dng");
    fs::write(&input, colour_dng()).unwrap();
    let output = dir.join("R0001_mono-merge4.dng");
    fs::write(&output, b"stale").unwrap();

    let out = grmono(&["--overwrite", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", text(&out));
    assert_ne!(fs::read(&output).unwrap(), b"stale");
    // No temporary files left behind.
    assert_eq!(names(&dir), ["R0001.dng", "R0001_mono-merge4.dng"]);
}

#[test]
fn out_dir_mode_and_filter_shape_the_name() {
    let dir = scratch("outdir");
    let input = dir.join("R0001.dng");
    fs::write(&input, colour_dng()).unwrap();
    let out_dir = dir.join("converted/nested");
    let i = input.to_str().unwrap();
    let o = out_dir.to_str().unwrap();

    let out = grmono(&["--mode", "pixel", "--filter", "red", "--out-dir", o, i]);
    let log = text(&out);
    assert!(out.status.success(), "{log}");
    assert!(
        log.contains("grid of dots"),
        "pixel + filter must warn: {log}"
    );

    assert!(grmono(&["--weights", "1,0.5,0", "--out-dir", o, i])
        .status
        .success());
    let out = grmono(&[
        "--mode",
        "pixel-local",
        "--filter",
        "red",
        "--out-dir",
        o,
        i,
    ]);
    let log = text(&out);
    assert!(out.status.success(), "{log}");
    assert!(
        !log.contains("grid of dots"),
        "pixel-local + filter has no grid to warn about: {log}"
    );
    assert_eq!(
        names(&out_dir),
        [
            "R0001_mono-merge4-w1_0.5_0.dng",
            "R0001_mono-pixel-local-red.dng",
            "R0001_mono-pixel-red.dng"
        ]
    );
    assert_eq!(names(&dir), ["R0001.dng", "converted"]);
}

#[test]
fn two_inputs_with_one_output_name_do_not_clobber_each_other() {
    let dir = scratch("collide");
    fs::create_dir_all(dir.join("a")).unwrap();
    fs::create_dir_all(dir.join("b")).unwrap();
    fs::write(dir.join("a/R0001.dng"), colour_dng()).unwrap();
    fs::write(dir.join("b/R0001.dng"), colour_dng()).unwrap();
    let out = grmono(&[
        "--out-dir",
        dir.join("out").to_str().unwrap(),
        dir.join("a").to_str().unwrap(),
        dir.join("b").to_str().unwrap(),
    ]);
    let log = text(&out);
    assert!(!out.status.success());
    assert!(log.contains("1 converted, 0 skipped, 1 failed"), "{log}");
    assert!(log.contains("also writes"), "{log}");
}

#[test]
fn missing_inputs_fail_and_bad_options_are_usage_errors() {
    let out = grmono(&["/definitely/not/here.dng"]);
    assert!(!out.status.success());
    assert!(text(&out).contains("no such file or folder"));

    let out = grmono(&["--weights", "1,2", "x.dng"]);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
}

#[test]
fn raw_files_that_are_not_dng_get_one_note_per_folder() {
    let dir = scratch("non-dng-raw");
    fs::write(dir.join("a.dng"), colour_dng()).unwrap();
    for name in ["b.CR2", "c.cr2", "d.RAF"] {
        fs::write(dir.join(name), b"proprietary raw").unwrap();
    }
    fs::write(dir.join("b.xmp"), b"<x:xmpmeta/>").unwrap();

    let out = grmono(&[dir.to_str().unwrap()]);
    let log = text(&out);
    assert!(out.status.success(), "{log}");
    assert!(log.contains("1 converted, 0 skipped, 0 failed"), "{log}");
    assert!(
        log.contains("3 raw files not in DNG format left alone (CR2, RAF)"),
        "{log}"
    );
    assert!(log.contains("Adobe DNG Converter"), "{log}");
    assert!(!log.contains("xmp"), "{log}");
}

#[test]
fn a_non_dng_file_named_directly_says_how_to_convert_it() {
    let dir = scratch("named-non-dng");
    // A valid little-endian TIFF with one tag and no DNGVersion.
    let tiff = [
        b'I', b'I', 42, 0, 8, 0, 0, 0, // header
        1, 0, // one entry
        0, 1, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, // ImageWidth = 1
        0, 0, 0, 0, // no next IFD
    ];
    let path = dir.join("x.CR2");
    fs::write(&path, tiff).unwrap();
    let out = grmono(&[path.to_str().unwrap()]);
    let log = text(&out);
    assert!(!out.status.success(), "{log}");
    assert!(log.contains("convert it to DNG first"), "{log}");
}

#[test]
fn a_raf_named_directly_says_how_to_convert_it() {
    // Fujifilm's RAF isn't TIFF at all, unlike CR2.
    let dir = scratch("named-raf");
    let path = dir.join("DSCF0001.RAF");
    fs::write(&path, b"FUJIFILMCCD-RAW 0201FF383501").unwrap();
    let out = grmono(&[path.to_str().unwrap()]);
    let log = text(&out);
    assert!(!out.status.success(), "{log}");
    assert!(log.contains("convert it to DNG first"), "{log}");
}
