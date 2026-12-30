//! Win64 functions whose text once computed something else than their code
//! (#214). The bodies are compiled code from the reports; what
//! each returns is read from its instructions.

use std::process::Command;

use serde_json::Value;

#[path = "common/ask_again.rs"]
mod ask_again;
use ask_again::Answer as _;

#[path = "common/native_fixtures.rs"]
mod fixtures;

const BASE: u64 = 0x1_4000_1000;

/// ```text
/// movsxd rax, ecx
/// mov rcx, rax
/// shr rcx, 3
/// or cl, 0xff
/// test al, 1
/// jne 1f
/// mov ecx, eax
/// xor ecx, 2
/// 1: mov eax, ecx
/// movsxd rdx, ecx
/// add ecx, 0xffff
/// sar eax, 1
/// shr ecx, 5
/// shr eax, 27
/// or eax, 10
/// imul rax, rdx
/// or rax, rcx
/// ret
/// ```
const WIDE: &[u8] = &[
    0x48, 0x63, 0xc1, 0x48, 0x89, 0xc1, 0x48, 0xc1, 0xe9, 0x03, 0x80, 0xc9, 0xff, 0xa8, 0x01, 0x75,
    0x05, 0x89, 0xc1, 0x83, 0xf1, 0x02, 0x89, 0xc8, 0x48, 0x63, 0xd1, 0x81, 0xc1, 0xff, 0xff, 0x00,
    0x00, 0xd1, 0xf8, 0xc1, 0xe9, 0x05, 0xc1, 0xe8, 0x1b, 0x83, 0xc8, 0x0a, 0x48, 0x0f, 0xaf, 0xc2,
    0x48, 0x09, 0xc8, 0xc3,
];
/// `functions` in one image, each at the next multiple of 16, with the data
/// the examples read behind them.
fn image(functions: &[&[u8]]) -> Vec<u8> {
    let mut text = Vec::new();
    for function in functions {
        text.resize(text.len().next_multiple_of(16), 0xcc);
        text.extend_from_slice(function);
    }
    let mut data = Vec::new();
    for value in [1_u64 << 63, 0, 2.0_f64.to_bits(), 1000.0_f64.to_bits()] {
        data.extend(value.to_le_bytes());
    }
    fixtures::pe64_sections(&text, &data)
}

/// The text of the function at `offset` of the code, which is complete.
fn decompile(label: &str, functions: &[&[u8]], offset: u64) -> String {
    let scratch = fixtures::Scratch::new(label);
    let path = fixtures::write(&scratch.0, &image(functions));
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(["decompile", path.to_str().unwrap()])
        .arg(format!("{:#x}", BASE + offset))
        .arg("--store")
        .arg(scratch.0.join("store"))
        .answer()
        .expect("running zword");
    let answer: Value = serde_json::from_slice(&output.stdout).expect("JSON output");
    assert_eq!(answer["decompilation"]["status"], "complete", "{answer}");
    answer["pseudocode"]
        .as_str()
        .expect("pseudocode")
        .to_owned()
}

/// `or cl, 0xff` writes a byte of a value whose upper bits are shifted down
/// into the result: `wide(0)` is 0x814.
#[test]
fn a_result_made_from_bits_above_a_written_byte_is_not_that_byte() {
    let text = decompile("wrong-wide", &[WIDE], 0);
    assert!(text.starts_with("uint64_t "), "{text}");
}

/// ```text
/// movsxd rax, ecx
/// mov [rdx], eax
/// shr rax, 3
/// mov [rdx+4], eax
/// mov al, 1
/// ret
/// ```
///
/// No instruction reads above AL once it is written.
#[test]
fn a_byte_written_last_is_still_the_result() {
    let code = [
        0x48, 0x63, 0xc1, 0x89, 0x02, 0x48, 0xc1, 0xe8, 0x03, 0x89, 0x42, 0x04, 0xb0, 0x01, 0xc3,
    ];
    let text = decompile("wrong-byte", &[&code], 0);
    assert!(text.contains("uint8_t "), "{text}");
    assert!(!text.contains("uint64_t sub"), "{text}");
}
