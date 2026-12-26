//! A one-function request and a sweep of one image print one text.
//!
//! The explicit-returns layer (semantic profile bit 99) is carried by the
//! sweep keys of little-endian ELF64 AArch64 and little-endian ELF32 ARM
//! images only. A big-endian AArch64 image plans another key, and its
//! graphs say `elf` and `aarch64` like those of a little-endian one, so a
//! `decompile` of it once selected the layer its sweep did not: the same
//! function printed `return x0;` from one and `return;` from the other.
//!
//! The fixtures are those of `tests/fixtures/explicit_returns` (see its
//! README): `returns.c` built for little-endian and for big-endian AArch64.

use std::path::{Path, PathBuf};
use std::process::Command;

use base64::Engine;
use serde_json::Value;

#[path = "common/ask_again.rs"]
mod ask_again;
use ask_again::Answer as _;

#[path = "common/native_fixtures.rs"]
mod fixtures;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/explicit_returns")
        .join(name)
}

fn zword(store: &Path, arguments: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(arguments)
        .arg("--store")
        .arg(store)
        .answer()
        .expect("running zword");
    assert!(
        output.status.success(),
        "{arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 output")
}

/// (address, status, pseudocode) of every function the sweep of `file`
/// exports.
fn swept(scratch: &fixtures::Scratch, file: &str) -> Vec<(String, String, String)> {
    let export = scratch.0.join(format!("{file}.tsv"));
    zword(
        &scratch.0.join("sweep"),
        &[
            "sweep-export",
            fixture(file).to_str().unwrap(),
            "--output",
            export.to_str().unwrap(),
            "--workers",
            "1",
        ],
    );
    std::fs::read_to_string(&export)
        .unwrap()
        .lines()
        .map(|line| {
            let row: Vec<&str> = line.split('\t').collect();
            let text = base64::engine::general_purpose::STANDARD
                .decode(row[2])
                .unwrap();
            (
                row[0].to_owned(),
                row[1].to_owned(),
                String::from_utf8(text).unwrap(),
            )
        })
        .collect()
}

/// The answer of `decompile` for the function at `address`, from a store
/// no sweep has written to.
fn one(scratch: &fixtures::Scratch, file: &str, address: &str) -> Value {
    let answer = zword(
        &scratch.0.join("one"),
        &["decompile", fixture(file).to_str().unwrap(), address],
    );
    serde_json::from_str(&answer).expect("JSON output")
}

/// Every function of both images: the text and the status of `decompile`
/// are those of the sweep's row. Both images state the register at the
/// returns of the four functions the layer changes (`scale_or_keep`,
/// `hand_back`, `hand_join` and `skip`): the big-endian one since 0.2.5,
/// through the shared results of bit 60, which its sweep key has.
#[test]
fn decompile_and_sweep_agree_on_both_byte_orders() {
    for file in ["returns-clang-O2.a64", "returns-clang-O2.a64be"] {
        let scratch = fixtures::Scratch::new(&format!("explicit-returns-{file}"));
        let rows = swept(&scratch, file);
        // The twelve functions of `returns.c` and the PLT stubs.
        assert!(rows.len() >= 12, "{file}: {} rows", rows.len());
        let mut bare = 0;
        let mut entry = 0;
        for (address, status, text) in &rows {
            let answer = one(&scratch, file, address);
            let name = answer["function"]["name"].as_str().unwrap_or(address);
            assert_eq!(
                answer["pseudocode"].as_str().unwrap().trim_end(),
                text.trim_end(),
                "{file} {name}"
            );
            assert_eq!(answer["status"].as_str().unwrap(), status, "{file} {name}");
            let declared = text
                .lines()
                .find(|line| line.ends_with(" {") && !line.starts_with([' ', '/']))
                .is_some_and(|line| !line.starts_with("void "));
            if declared {
                // A path that has only what a call of a function without a
                // result left says so beside its `return;`.
                bare += text
                    .lines()
                    .filter(|line| line.trim_end().ends_with("return;"))
                    .count();
            }
            entry += text.matches("as the function received it */").count();
            entry += usize::from(text.contains("return x0;"));
        }
        assert_eq!(bare, 0, "{file}");
        assert!(entry >= 3, "{file}: {entry}");
    }
}

/// The text of `name` in the Mach-O image `file`. `decompile` and the sweep
/// print the same one, and so does a second read of the stored answer.
fn agreed(
    scratch: &fixtures::Scratch,
    rows: &[(String, String, String)],
    file: &str,
    name: &str,
) -> String {
    let answer = one(scratch, file, name);
    let text = answer["pseudocode"].as_str().unwrap();
    let address = answer["address"].as_str().unwrap();
    let (_, status, row) = rows.iter().find(|row| row.0 == address).unwrap();
    assert_eq!(row.trim_end(), text.trim_end(), "{name}");
    assert_eq!(answer["status"].as_str().unwrap(), status, "{name}");
    assert_eq!(one(scratch, file, name)["pseudocode"], text, "{name}");
    text.to_owned()
}

/// The first line of a definition.
fn header(text: &str) -> &str {
    text.lines()
        .find(|line| line.ends_with(" {") && line.contains('('))
        .unwrap()
}

/// A Mach-O arm64 function whose only return hides its result is declared with
/// one where a caller reads X0 after a call, and stays `void` where none does,
/// although the body leaves the same join.
#[test]
fn a_macho_arm64_result_a_caller_reads_is_stated() {
    let file = "concealed-clang-O1.macho";
    let scratch = fixtures::Scratch::new("explicit-returns-concealed");
    let rows = swept(&scratch, file);
    let gcd = agreed(&scratch, &rows, file, "_gcd");
    assert!(!header(&gcd).starts_with("void "), "{gcd}");
    assert!(
        gcd.contains("return x0;") && !gcd.contains("return;"),
        "{gcd}"
    );
    let mark = agreed(&scratch, &rows, file, "_mark");
    assert!(header(&mark).starts_with("void "), "{mark}");
}

/// A path that ends in `free` leaves no result. What another path leaves in X0
/// is none either, unless the function writes it for the return or a caller
/// uses it.
#[test]
fn a_macho_arm64_function_with_an_empty_path_returns_nothing() {
    const NOTE: &str = "the return value is not shown: on one path x0 holds only";
    let file = "empty-path-clang-O1.macho";
    let scratch = fixtures::Scratch::new("explicit-returns-empty-path");
    let rows = swept(&scratch, file);
    let drop = agreed(&scratch, &rows, file, "_drop_box");
    assert!(header(&drop).starts_with("void "), "{drop}");
    assert!(drop.contains(NOTE), "{drop}");
    // The call stays, and no return names what it left.
    assert!(
        drop.contains("measure(x0)") && drop.contains("free("),
        "{drop}"
    );
    assert!(!drop.contains("return measure"), "{drop}");
    let shows = |line: &str| line.contains("return ") && !line.trim_start().starts_with("//");
    assert!(!drop.lines().any(shows), "{drop}");
    for name in ["_close_box", "_try_close", "_read_all_the_same"] {
        let text = agreed(&scratch, &rows, file, name);
        assert!(!header(&text).starts_with("void "), "{text}");
        assert!(!text.contains(NOTE), "{text}");
    }
}

/// `objc_release` returns nothing, so neither does a method that ends in it.
#[test]
fn a_method_that_ends_in_a_release_returns_nothing() {
    let file = "arc-clang-O1.macho";
    let scratch = fixtures::Scratch::new("explicit-returns-arc");
    let rows = swept(&scratch, file);
    let touch = agreed(&scratch, &rows, file, "-[Box touch]");
    assert!(header(&touch).starts_with("void "), "{touch}");
    assert!(!touch.contains("return objc_release"), "{touch}");
    let known = agreed(&scratch, &rows, file, "-[Box known]");
    assert!(!header(&known).starts_with("void "), "{known}");
}
