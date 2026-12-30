//! Win64 functions whose text once computed something else than their code
//! (#215). The bodies are compiled code from the reports; what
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
/// sub edx, ecx
/// cmp rcx, 7
/// mov rax, rcx
/// jb 1f
/// mov eax, 0xffff
/// 1: add rax, rdx
/// ret
/// ```
const CARRY: &[u8] = &[
    0x29, 0xca, 0x48, 0x83, 0xf9, 0x07, 0x48, 0x89, 0xc8, 0x72, 0x05, 0xb8, 0xff, 0xff, 0x00, 0x00,
    0x48, 0x01, 0xd0, 0xc3,
];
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
/// ```text
/// xor eax, eax
/// xorpd xmm1, xmm1
/// comisd xmm0, xmm1
/// seta al
/// ret
/// ```
const POSITIVE: &[u8] = &[
    0x31, 0xc0, 0x66, 0x0f, 0x57, 0xc9, 0x66, 0x0f, 0x2f, 0xc1, 0x0f, 0x97, 0xc0, 0xc3,
];
/// ```text
/// sub rsp, 40
/// call positive
/// cmp eax, 1
/// sbb eax, eax
/// and eax, 1
/// add eax, 1
/// add rsp, 40
/// ret
/// ```
const CALLER: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0xe8, 0xe7, 0xff, 0xff, 0xff, 0x83, 0xf8, 0x01, 0x19, 0xc0, 0x83, 0xe0,
    0x01, 0x83, 0xc0, 0x01, 0x48, 0x83, 0xc4, 0x28, 0xc3,
];
/// ```text
/// divsd xmm0, xmm1
/// ret
/// ```
const SCALED: &[u8] = &[0xf2, 0x0f, 0x5e, 0xc1, 0xc3];
/// ```text
/// push rbx
/// sub rsp, 32
/// mov ebx, ecx
/// movapd xmm0, xmm1
/// call scaled
/// pxor xmm1, xmm1
/// cvtsi2sd xmm1, ebx
/// addsd xmm0, xmm1
/// add rsp, 32
/// pop rbx
/// ret
/// ```
const CALLER2: &[u8] = &[
    0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xcb, 0x66, 0x0f, 0x28, 0xc1, 0xe8, 0xe0, 0xff, 0xff, 0xff,
    0x66, 0x0f, 0xef, 0xc9, 0xf2, 0x0f, 0x2a, 0xcb, 0xf2, 0x0f, 0x58, 0xc1, 0x48, 0x83, 0xc4, 0x20,
    0x5b, 0xc3,
];
/// ```text
/// sub rsp, 40
/// movsd xmm1, qword ptr [rip + two]
/// call scaled
/// add rsp, 40
/// ret
/// ```
const CALLER3: &[u8] = &[
    0x48, 0x83, 0xec, 0x28, 0xf2, 0x0f, 0x10, 0x0d, 0x34, 0x0f, 0x00, 0x00, 0xe8, 0xaf, 0xff, 0xff,
    0xff, 0x48, 0x83, 0xc4, 0x28, 0xc3,
];
/// ```text
/// mulsd xmm0, xmm0
/// ret
/// ```
const SQUARE: &[u8] = &[0xf2, 0x0f, 0x59, 0xc0, 0xc3];
/// ```text
/// push rsi
/// push rbx
/// sub rsp, 56
/// movaps [rsp+32], xmm6
/// movapd xmm6, xmm1
/// movapd xmm0, xmm1
/// mov ebx, ecx
/// mov rsi, r8
/// call square
/// comisd xmm6, xmm0
/// jb 2f
/// movsd xmm6, qword ptr [rip + thousand]
/// 2: pxor xmm0, xmm0
/// mov eax, ebx
/// cvtsi2sd xmm0, ebx
/// subsd xmm6, xmm0
/// xorpd xmm6, xmmword ptr [rip + signs]
/// movsd [rsi], xmm6
/// movaps xmm6, [rsp+32]
/// add rsp, 56
/// pop rbx
/// pop rsi
/// ret
/// ```
const CAPPED: &[u8] = &[
    0x56, 0x53, 0x48, 0x83, 0xec, 0x38, 0x0f, 0x29, 0x74, 0x24, 0x20, 0x66, 0x0f, 0x28, 0xf1, 0x66,
    0x0f, 0x28, 0xc1, 0x89, 0xcb, 0x4c, 0x89, 0xc6, 0xe8, 0xd3, 0xff, 0xff, 0xff, 0x66, 0x0f, 0x2f,
    0xf0, 0x72, 0x08, 0xf2, 0x0f, 0x10, 0x35, 0xed, 0x0e, 0x00, 0x00, 0x66, 0x0f, 0xef, 0xc0, 0x89,
    0xd8, 0xf2, 0x0f, 0x2a, 0xc3, 0xf2, 0x0f, 0x5c, 0xf0, 0x66, 0x0f, 0x57, 0x35, 0xbf, 0x0e, 0x00,
    0x00, 0xf2, 0x0f, 0x11, 0x36, 0x0f, 0x28, 0x74, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x38, 0x5b, 0x5e,
    0xc3,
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

/// Every example, where its calls and its data expect it.
fn all() -> [&'static [u8]; 9] {
    [
        CARRY, WIDE, POSITIVE, CALLER, SCALED, CALLER2, CALLER3, SQUARE, CAPPED,
    ]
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

/// The callee reads XMM0 before it writes it, so the caller, which names no
/// XMM register, hands its own on.
#[test]
fn a_float_parameter_handed_on_in_place_is_an_argument() {
    let text = decompile("wrong-handed", &[POSITIVE, CALLER], 0x10);
    assert!(text.contains("(/*xmm0*/ xmm0)"), "{text}");
    assert!(text.contains("(uint128_t xmm0)"), "{text}");
}

#[test]
fn both_float_arguments_of_a_callee_that_reads_both_are_shown() {
    let functions = all();
    let text = decompile("wrong-both", &functions, 0xa0);
    assert!(text.contains("(/*xmm0*/ xmm1, /*xmm1*/ xmm1)"), "{text}");
    // It never sets RCX, and the callee does not read it.
    let text = decompile("wrong-second", &functions, 0xd0);
    assert!(text.contains("(/*xmm0*/ xmm0, /*double*/ "), "{text}");
    assert!(!text.contains("rcx"), "{text}");
}

/// The callee reads XMM0 and R8D, and the caller sets neither.
///
/// ```text
/// caller: sub rsp, 0x28; call callee; add rsp, 0x28; ret
/// callee: cvtsi2sd xmm1, r8d; addsd xmm0, xmm1; ret
/// ```
#[test]
fn an_integer_argument_behind_a_float_one_is_handed_on_too() {
    let caller = [
        0x48, 0x83, 0xec, 0x28, 0xe8, 0x07, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
    ];
    let callee = [0xf2, 0x41, 0x0f, 0x2a, 0xc8, 0xf2, 0x0f, 0x58, 0xc1, 0xc3];
    let text = decompile("wrong-mixed", &[&caller, &callee], 0);
    assert!(text.contains("(/*xmm0*/ xmm0, "), "{text}");
    // RDX stands between the two, and the callee does not read it.
    assert!(text.contains("/*?*/ rdx, r8)"), "{text}");
}

/// What stands above the lane of a register an instruction writes is no
/// argument, and nor is a register that only one path sets.
///
/// ```text
/// caller:  sub rsp, 0x28; call callee; add rsp, 0x28; ret
/// lane:    movsd xmm1, xmm0; addsd xmm0, xmm1; ret
/// one_path: ucomisd xmm0, [rip]; jp L; movapd xmm1, xmm0; L: addsd xmm0, xmm1; ret
/// ```
#[test]
fn a_register_the_callee_sets_itself_is_no_argument() {
    let caller = [
        0x48, 0x83, 0xec, 0x28, 0xe8, 0x07, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
    ];
    let lane = [0xf2, 0x0f, 0x10, 0xc8, 0xf2, 0x0f, 0x58, 0xc1, 0xc3];
    let one_path = [
        0x66, 0x0f, 0x2e, 0x05, 0, 0, 0, 0, 0x7a, 0x04, 0x66, 0x0f, 0x28, 0xc8, 0xf2, 0x0f, 0x58,
        0xc1, 0xc3,
    ];
    for (label, callee) in [("wrong-lane", &lane[..]), ("wrong-one-path", &one_path)] {
        let text = decompile(label, &[&caller, callee], 0);
        assert!(text.contains("(/*xmm0*/ xmm0)"), "{label}: {text}");
        assert!(!text.contains("xmm1"), "{label}: {text}");
    }
}

/// The caller computes the one argument itself. What the callee reads of the
/// other registers is no argument of this call.
///
/// ```text
/// caller: sub rsp, 0x28; addsd xmm0, xmm0; call callee; add rsp, 0x28; ret
/// callee: cvtsi2sd xmm1, r8d; addsd xmm0, xmm1; ret
/// ```
#[test]
fn a_caller_that_sets_its_argument_passes_no_other() {
    let caller = [
        0x48, 0x83, 0xec, 0x28, 0xf2, 0x0f, 0x58, 0xc0, 0xe8, 0x13, 0, 0, 0, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ];
    let callee = [0xf2, 0x41, 0x0f, 0x2a, 0xc8, 0xf2, 0x0f, 0x58, 0xc1, 0xc3];
    let text = decompile("wrong-set", &[&caller, &callee], 0);
    assert!(text.contains("(/*double*/ (uint64_t)v1)"), "{text}");
}

/// The callee reads both registers of the first position: `movlps` keeps what
/// stands above the lane it writes. The argument is the pointer.
///
/// ```text
/// caller: sub rsp, 0x28; add rcx, 0x10; call callee; add rsp, 0x28; ret
/// callee: movlps xmm0, [rcx]; movups [rdx], xmm0; ret
/// ```
#[test]
fn an_xmm_register_beside_an_integer_one_the_callee_reads_is_no_argument() {
    let caller = [
        0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xc1, 0x10, 0xe8, 0x13, 0, 0, 0, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ];
    let callee = [0x0f, 0x12, 0x01, 0x0f, 0x11, 0x02, 0xc3];
    let text = decompile("wrong-pair", &[&caller, &callee], 0);
    assert!(text.contains("(rcx + "), "{text}");
    assert!(!text.contains("xmm0"), "{text}");
}
