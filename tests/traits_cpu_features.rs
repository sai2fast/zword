//! `zword traits`: instruction set extensions in the code.

mod traits_support;

use serde_json::{Value, json};
use traits_support::{Pe, folder, names, traits, write};

const ID: &str = "cpu-features";
const ASKS: &str = "asks the processor what it can do";

fn program(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut pe = Pe {
        machine,
        entry: (1, 0),
        ..Pe::default()
    };
    pe.sections
        .push((".text".to_owned(), code.to_vec(), 0x6000_0020));
    pe.build()
}

fn finding<'a>(report: &'a Value, name: &str) -> &'a Value {
    assert_eq!(report["checked"][0], ID, "{report}");
    report["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .find(|finding| finding["name"] == name)
        .unwrap_or_else(|| panic!("{name}: {report}"))
}

fn at(file: &[u8], finding: &Value, bytes: &[u8]) {
    let offset = finding["evidence"][0]["file_offset"]
        .as_u64()
        .expect("offset") as usize;
    assert_eq!(&file[offset..offset + bytes.len()], bytes, "{finding}");
}

const VPADDD: &[u8] = &[0xc5, 0xfd, 0xfe, 0xc1];
const VPADDD_512: &[u8] = &[0x62, 0xf1, 0x7d, 0x48, 0xfe, 0xc1];
const AESENC: &[u8] = &[0x66, 0x0f, 0x38, 0xdc, 0xc1];
const SHA: &[u8] = &[0x0f, 0x38, 0xcb, 0xc1];
const POPCNT: &[u8] = &[0xf3, 0x0f, 0xb8, 0xc1];
const FMA: &[u8] = &[0xc4, 0xe2, 0xf5, 0xb8, 0xc2];

/// The entry asks and calls a function behind a table; a function that
/// nothing names follows.
fn x64() -> Vec<u8> {
    let mut code = vec![0x0f, 0xa2, 0x31, 0xc9, 0x0f, 0x01, 0xd0];
    code.extend(VPADDD);
    // Over a return and 8 bytes of data to the function.
    code.extend([0xe8, 9, 0, 0, 0, 0xc3]);
    code.push(0x06);
    code.extend(FMA);
    code.extend([0x06, 0x06]);
    for instruction in [VPADDD_512, AESENC, SHA, &[0xc3, 0x06]] {
        code.extend(instruction);
    }
    code.extend([0x90; 20]);
    code.extend(POPCNT);
    code.push(0xc3);
    code
}

#[test]
fn follows_the_code_of_an_x64_program() {
    let folder = folder("cpu-features-x64");
    let file = program(0x8664, &x64());
    let report = traits(&write(&folder, "a.exe", &file), ID);
    for (name, bytes, mnemonic) in [
        ("AVX2 instructions", VPADDD, "vpaddd"),
        ("AVX512F instructions", VPADDD_512, "vpaddd"),
        ("AES instructions", AESENC, "aesenc"),
        ("SHA instructions", SHA, "sha256rnds2"),
    ] {
        let found = finding(&report, name);
        assert_eq!(found["certainty"], "observed");
        assert_eq!(
            found["facts"],
            json!({ "architecture": "x86_64", "count": 1, "instructions": [mnemonic] })
        );
        at(&file, found, bytes);
    }
    let asked = finding(&report, ASKS);
    assert_eq!(
        asked["facts"]["instructions"],
        json!({ "cpuid": 1, "xgetbv": 1 })
    );
    at(&file, asked, &[0x0f, 0xa2]);
    // Nothing leads to the last function, so it can be data.
    let unreached = finding(&report, "POPCNT instructions in code that is not reached");
    assert_eq!(unreached["certainty"], "inferred");
    assert_eq!(unreached["facts"]["may_be_data"], true);
    at(&file, unreached, POPCNT);
    // One instruction between bytes that are none is not reported.
    assert_eq!(report["findings"].as_array().map(Vec::len), Some(6));
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn follows_the_code_of_an_arm64_program() {
    let folder = folder("cpu-features-arm64");
    // mrs x0, id_aa64isar0_el1; aese; bfmmla; ptrue; add z0.s; ldadd; sm4e;
    // cbz over a word of SHA512 that is data; add v0.4s; ret.
    let code = words(&[
        0xd538_0600,
        0x4e28_4820,
        0x6e42_ec20,
        0x2518_e3e0,
        0x04a2_0020,
        0xf820_0041,
        0xcec0_8420,
        0x1400_0002,
        0xce62_8020,
        0x4ea2_8420,
        0xd65f_03c0,
    ]);
    let file = program(0xaa64, &code);
    let report = traits(&write(&folder, "a.exe", &file), ID);
    for (name, count, word) in [
        ("AES instructions", 1, 0x4e28_4820u32),
        // The decoder knows neither of the next two; the path goes on.
        ("BF16 instructions", 1, 0x6e42_ec20),
        ("SVE instructions", 2, 0x2518_e3e0),
        ("LSE instructions", 1, 0xf820_0041),
        ("SM4 instructions", 1, 0xcec0_8420),
        ("NEON instructions", 1, 0x4ea2_8420),
    ] {
        let found = finding(&report, name);
        assert_eq!(found["certainty"], "observed");
        assert_eq!(found["facts"]["count"], count, "{found}");
        assert_eq!(found["facts"]["architecture"], "aarch64");
        at(&file, found, &word.to_le_bytes());
    }
    let asked = finding(&report, ASKS);
    assert_eq!(
        asked["facts"]["instructions"],
        json!({ "mrs ID_AA64ISAR0_EL1": 1 })
    );
    assert_eq!(report["findings"].as_array().map(Vec::len), Some(7));
}

#[test]
fn plain_code_and_texts_have_no_finding() {
    let folder = folder("cpu-features-none");
    // SSE2 belongs to every x64 processor, endbr64 and pause are skipped by
    // older ones; the names of extensions are texts.
    let mut code = vec![
        0xf3, 0x0f, 0x1e, 0xfa, 0x66, 0x0f, 0xfe, 0xc1, 0xf3, 0x90, 0xc3,
    ];
    code.extend(b"\0AVX2 cpuid xgetbv sse4.1 AES-NI");
    let path = write(&folder, "a.exe", &program(0x8664, &code));
    assert!(names(&path, ID).is_empty());
    // An ARM64 program with scalar code: fadd s0, s1, s2; fcvt s0, h1; ret.
    let code = words(&[0x1e22_2820, 0x1ee2_4020, 0xd65f_03c0]);
    let path = write(&folder, "b.exe", &program(0xaa64, &code));
    assert!(names(&path, ID).is_empty());
    // Nothing to run at all, but an import that asks.
    let library = Pe {
        dll: true,
        ..Pe::importing(&[("KERNEL32.dll", &["IsProcessorFeaturePresent", "Sleep"])])
    };
    let path = write(&folder, "c.dll", &library.build());
    assert_eq!(
        names(&path, ID),
        ["takes a function that tells what the processor can do"]
    );
}

#[test]
fn code_that_cannot_be_read_is_not_checked() {
    let folder = folder("cpu-features-damaged");
    let refused = |name: &str, bytes: &[u8]| {
        let report = traits(&write(&folder, name, bytes), ID);
        assert_eq!(
            report["not_checked"][0]["criterion"], ID,
            "{name}: {report}"
        );
        assert_eq!(report["findings"], json!([]));
    };
    // 32-bit ARM and a processor that does not exist.
    refused("arm.exe", &program(0x01c4, &[0; 64]));
    refused("other.exe", &program(0x7777, &[0; 64]));
    // The code ends before its section does.
    let mut code = x64();
    code.resize(0x3000, 0x90);
    let file = program(0x8664, &code);
    refused("cut.exe", &file[..file.len() - 0x1000]);
    // A section that says it is almost 4 GiB long.
    let mut forged = file.clone();
    let name = forged
        .windows(5)
        .position(|five| five == b".text")
        .expect("section");
    forged[name + 8..name + 12].copy_from_slice(&0xf000_0000u32.to_le_bytes());
    forged[name + 16..name + 20].copy_from_slice(&0xf000_0000u32.to_le_bytes());
    refused("forged.exe", &forged);
    // A universal file whose processors lie behind its end.
    let mut universal = vec![0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 2];
    universal.extend([0xff; 40]);
    refused("universal", &universal);
}
