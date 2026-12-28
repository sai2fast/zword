//! SSE2 packed conversions (IR schema 48) against the host processor.
//!
//! Unlike the rest of the emulator tests, the expected values here are not
//! worked out by hand: each instruction's bytes run on the CPU this test
//! runs on, and the emulator lifts and evaluates the same bytes. The two
//! 128-bit results must be equal for every input, in the register form and
//! in the memory form. The destination register holds all ones before the
//! instruction, so a lane the model failed to write shows.
//!
//! The comparison covers the default MXCSR (round to nearest even, all
//! exceptions masked), which is the only state the emulator models.

use std::arch::asm;

use super::*;

const TEXT: u64 = 0x1_4000_1000;

/// `movdqu xmm0, [rcx]`; `movdqu xmm1, [rdx]`; the conversion
/// `xmm1 <- xmm0`; `movdqu [rdx], xmm1`; `ret`.
fn register_form(conversion: &[u8]) -> Vec<u8> {
    let mut code = vec![0xf3, 0x0f, 0x6f, 0x01, 0xf3, 0x0f, 0x6f, 0x0a];
    code.extend_from_slice(conversion);
    code.extend_from_slice(&[0xf3, 0x0f, 0x7f, 0x0a, 0xc3]);
    code
}

/// `movdqu xmm1, [rdx]`; the conversion `xmm1 <- [rcx]`;
/// `movdqu [rdx], xmm1`; `ret`.
fn memory_form(conversion: &[u8]) -> Vec<u8> {
    let mut code = vec![0xf3, 0x0f, 0x6f, 0x0a];
    code.extend_from_slice(conversion);
    code.extend_from_slice(&[0xf3, 0x0f, 0x7f, 0x0a, 0xc3]);
    code
}

fn hex(value: u128) -> String {
    value
        .to_le_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The 16 bytes the emulated routine leaves in its second argument.
fn emulated(fixture: &Fixture, input: u128) -> u128 {
    let arguments = [
        format!("hex:{}", hex(input)),
        format!("hex:{}", hex(u128::MAX)),
    ];
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let (status, body) = go(fixture, &request(TEXT, &arguments));
    assert_eq!(status, "complete", "{body:?}");
    assert_eq!(reason(&body), "returned", "{body:?}");
    let ranges = body["memory_written"]["ranges"].as_array().unwrap();
    let row = ranges
        .iter()
        .find(|row| row["region"] == "buffer arg:2")
        .unwrap_or_else(|| panic!("no write to the output buffer: {body:?}"));
    assert_eq!(row["length"], 16, "{body:?}");
    let text = row["bytes"].as_str().unwrap();
    let mut bytes = [0_u8; 16];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).unwrap();
    }
    u128::from_le_bytes(bytes)
}

/// One conversion: its register form `xmm1 <- xmm0` and its memory form
/// `xmm1 <- [rcx]`, each as the bytes the emulator lifts and as a routine
/// that executes the same bytes on the host.
struct Conversion {
    name: &'static str,
    register_bytes: &'static [u8],
    memory_bytes: &'static [u8],
    register_native: fn(u128) -> u128,
    memory_native: fn(u128) -> u128,
}

/// A memory operand. A conversion that reads 128 bits from memory faults when
/// they are not 16-byte aligned.
#[repr(C, align(16))]
struct Operand([u8; 16]);

macro_rules! conversion {
    ($name:literal, [$($register:literal),+], [$($memory:literal),+]) => {{
        fn register_native(input: u128) -> u128 {
            let input = input.to_le_bytes();
            let mut output = [0_u8; 16];
            // SAFETY: SSE2 is part of the x86-64 baseline. The block reads
            // 16 bytes of `input`, writes 16 bytes of `output`, and
            // declares the two vector registers it changes.
            unsafe {
                asm!(
                    "movdqu xmm0, xmmword ptr [{input}]",
                    "pcmpeqd xmm1, xmm1",
                    concat!(".byte ", stringify!($($register),+)),
                    "movdqu xmmword ptr [{output}], xmm1",
                    input = in(reg) input.as_ptr(),
                    output = in(reg) output.as_mut_ptr(),
                    out("xmm0") _,
                    out("xmm1") _,
                    options(nostack),
                );
            }
            u128::from_le_bytes(output)
        }
        fn memory_native(input: u128) -> u128 {
            let input = Operand(input.to_le_bytes());
            let mut output = [0_u8; 16];
            // SAFETY: as above; the instruction reads at most the 16
            // bytes RCX points to, which `Operand` aligns to 16.
            unsafe {
                asm!(
                    "pcmpeqd xmm1, xmm1",
                    concat!(".byte ", stringify!($($memory),+)),
                    "movdqu xmmword ptr [{output}], xmm1",
                    in("rcx") input.0.as_ptr(),
                    output = in(reg) output.as_mut_ptr(),
                    out("xmm1") _,
                    options(nostack),
                );
            }
            u128::from_le_bytes(output)
        }
        Conversion {
            name: $name,
            register_bytes: &[$($register),+],
            memory_bytes: &[$($memory),+],
            register_native,
            memory_native,
        }
    }};
}

fn conversions() -> Vec<Conversion> {
    vec![
        conversion!(
            "cvtdq2pd",
            [0xf3, 0x0f, 0xe6, 0xc8],
            [0xf3, 0x0f, 0xe6, 0x09]
        ),
        conversion!("cvtdq2ps", [0x0f, 0x5b, 0xc8], [0x0f, 0x5b, 0x09]),
        conversion!("cvtps2pd", [0x0f, 0x5a, 0xc8], [0x0f, 0x5a, 0x09]),
        conversion!(
            "cvtpd2ps",
            [0x66, 0x0f, 0x5a, 0xc8],
            [0x66, 0x0f, 0x5a, 0x09]
        ),
        conversion!(
            "cvtps2dq",
            [0x66, 0x0f, 0x5b, 0xc8],
            [0x66, 0x0f, 0x5b, 0x09]
        ),
        conversion!(
            "cvtpd2dq",
            [0xf2, 0x0f, 0xe6, 0xc8],
            [0xf2, 0x0f, 0xe6, 0x09]
        ),
        conversion!(
            "cvttps2dq",
            [0xf3, 0x0f, 0x5b, 0xc8],
            [0xf3, 0x0f, 0x5b, 0x09]
        ),
        conversion!(
            "cvttpd2dq",
            [0x66, 0x0f, 0xe6, 0xc8],
            [0x66, 0x0f, 0xe6, 0x09]
        ),
    ]
}

/// Doubleword lanes: signed integers at the limits and at the precision
/// edge of single precision, and single-precision values at the rounding
/// ties, the doubleword range limits, the subnormals, the infinities and
/// quiet, signaling and negative NaNs.
fn doublewords() -> Vec<u32> {
    let mut lanes: Vec<u32> = [
        0_i32,
        1,
        -1,
        i32::MIN,
        i32::MAX,
        i32::MIN + 1,
        16_777_216,
        16_777_217,
        16_777_219,
        -16_777_217,
        0x7fff_ffc0,
        0x7fff_ffbf,
        123_456_789,
        -987_654_321,
    ]
    .iter()
    .map(|value| *value as u32)
    .collect();
    lanes.extend(
        [
            0.0_f32,
            -0.0,
            0.5,
            -0.5,
            1.5,
            2.5,
            -2.5,
            0.499_999_97,
            1.0e-10,
            2_147_483_520.0,
            2_147_483_648.0,
            -2_147_483_648.0,
            -2_147_483_904.0,
            4_294_967_296.0,
            1.0e10,
            -1.0e10,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]
        .iter()
        .map(|value| value.to_bits()),
    );
    lanes.extend([
        0x0000_0001, // smallest subnormal
        0x807f_ffff, // largest negative subnormal
        0x7fc0_0000, // quiet NaN
        0x7fa1_2345, // signaling NaN with a payload
        0xffc0_0001, // negative quiet NaN with a payload
        0xff80_0001, // negative signaling NaN
        0x7fff_ffff, // quiet NaN, full payload
    ]);
    lanes
}

/// Quadword lanes: double-precision values at the doubleword range limits
/// and rounding ties, at the single-precision rounding ties, overflow and
/// underflow, and NaNs whose payload does and does not fit a single.
fn quadwords() -> Vec<u64> {
    let mut lanes: Vec<u64> = [
        0.0_f64,
        -0.0,
        0.5,
        -0.5,
        1.5,
        2.5,
        -2.5,
        0.499_999_999_999_999_94,
        2_147_483_647.0,
        2_147_483_647.4,
        2_147_483_647.5,
        2_147_483_648.0,
        -2_147_483_648.0,
        -2_147_483_648.5,
        -2_147_483_648.9,
        -2_147_483_649.0,
        4_294_967_296.5,
        1.0e300,
        -1.0e300,
        1.0e-300,
        1.0e-320,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        // Halfway between two singles (ties to even), and just above it.
        1.0 + 1.0 / 16_777_216.0,
        1.0 + 1.0 / 16_777_216.0 + 1.0 / 1_125_899_906_842_624.0,
        1.0 + 3.0 / 16_777_216.0,
        // Just below and at the value that rounds to single infinity.
        3.402_823_567_797_336_5e38,
        3.402_823_567_797_336_6e38,
        // The single subnormal range.
        1.0e-40,
        7.0e-46,
        1.401_298_464_324_817e-45,
        16_777_217.0,
    ]
    .iter()
    .map(|value| value.to_bits())
    .collect();
    lanes.extend([
        0x0000_0000_0000_0001, // smallest subnormal
        0x7ff8_0000_0000_0000, // quiet NaN
        0x7ff4_0000_1234_5678, // signaling NaN, payload beyond a single
        0xfff0_0000_0000_0001, // negative signaling NaN, low payload only
        0xfff8_1234_5678_9abc, // negative quiet NaN with a payload
        0x7fff_ffff_ffff_ffff, // quiet NaN, full payload
    ]);
    lanes
}

/// Every lane value in every lane position: four doublewords or two
/// quadwords per input, rotating through the list.
fn inputs() -> Vec<u128> {
    let doublewords = doublewords();
    let quadwords = quadwords();
    let mut inputs = Vec::new();
    for start in 0..doublewords.len() {
        let lane = |offset: usize| u128::from(doublewords[(start + offset) % doublewords.len()]);
        inputs.push(lane(0) | (lane(1) << 32) | (lane(5) << 64) | (lane(11) << 96));
    }
    for start in 0..quadwords.len() {
        let lane = |offset: usize| u128::from(quadwords[(start + offset) % quadwords.len()]);
        inputs.push(lane(0) | (lane(7) << 64));
        inputs.push(lane(7) | (lane(0) << 64));
    }
    inputs
}

#[test]
fn packed_conversions_match_the_host_processor() {
    let inputs = inputs();
    let mut compared = 0;
    for conversion in conversions() {
        let register = open(
            &format!("emu-native-{}-register", conversion.name),
            &pe(&register_form(conversion.register_bytes)),
        );
        let memory = open(
            &format!("emu-native-{}-memory", conversion.name),
            &pe(&memory_form(conversion.memory_bytes)),
        );
        for &input in &inputs {
            let expected = (conversion.register_native)(input);
            assert_eq!(
                (conversion.memory_native)(input),
                expected,
                "{}: the host's two forms differ for {input:#034x}",
                conversion.name
            );
            for (form, fixture) in [("register", &register), ("memory", &memory)] {
                let actual = emulated(fixture, input);
                assert_eq!(
                    actual, expected,
                    "{} ({form} form) of {input:#034x}: emulator {actual:#034x}, host {expected:#034x}",
                    conversion.name
                );
                compared += 1;
            }
        }
    }
    // Eight instructions, two forms, every input.
    assert_eq!(compared, 8 * 2 * inputs.len());
    assert!(inputs.len() >= 100);
}

#[test]
fn the_host_executes_the_instruction_the_bytes_decode_to() {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic};
    let expected = [
        Mnemonic::Cvtdq2pd,
        Mnemonic::Cvtdq2ps,
        Mnemonic::Cvtps2pd,
        Mnemonic::Cvtpd2ps,
        Mnemonic::Cvtps2dq,
        Mnemonic::Cvtpd2dq,
        Mnemonic::Cvttps2dq,
        Mnemonic::Cvttpd2dq,
    ];
    for (conversion, mnemonic) in conversions().iter().zip(expected) {
        for bytes in [conversion.register_bytes, conversion.memory_bytes] {
            let instruction = Decoder::with_ip(64, bytes, TEXT, DecoderOptions::NONE).decode();
            assert_eq!(instruction.len(), bytes.len(), "{}", conversion.name);
            assert_eq!(instruction.mnemonic(), mnemonic, "{}", conversion.name);
            assert_eq!(
                format!("{mnemonic:?}").to_ascii_lowercase(),
                conversion.name
            );
        }
    }
    // A hand-checked anchor, independent of the emulator: 1 and -2 as
    // doublewords are 1.0 and -2.0 as doubles.
    let all = conversions();
    let input = 1_u128 | (u128::from(-2_i32 as u32) << 32) | (0xdead_beef_u128 << 64);
    assert_eq!(
        (all[0].register_native)(input),
        u128::from(1.0_f64.to_bits()) | (u128::from((-2.0_f64).to_bits()) << 64)
    );
}

/// The 16 bytes the emulated routine leaves in its second argument when
/// that argument starts as `destination`.
fn emulated_pair(fixture: &Fixture, source: u128, destination: u128) -> u128 {
    let arguments = [
        format!("hex:{}", hex(source)),
        format!("hex:{}", hex(destination)),
    ];
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let (status, body) = go(fixture, &request(TEXT, &arguments));
    assert_eq!(status, "complete", "{body:?}");
    assert_eq!(reason(&body), "returned", "{body:?}");
    let ranges = body["memory_written"]["ranges"].as_array().unwrap();
    let row = ranges
        .iter()
        .find(|row| row["region"] == "buffer arg:2")
        .unwrap_or_else(|| panic!("no write to the output buffer: {body:?}"));
    let text = row["bytes"].as_str().unwrap();
    let mut bytes = [0_u8; 16];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).unwrap();
    }
    u128::from_le_bytes(bytes)
}

/// One packed operation `xmm1 <- xmm1 op xmm0` (register form) and
/// `xmm1 <- xmm1 op [rcx]` (memory form), run on the host with XMM1 loaded
/// from the destination first.
struct Arithmetic {
    name: &'static str,
    register_bytes: &'static [u8],
    memory_bytes: &'static [u8],
    register_native: fn(u128, u128) -> u128,
    memory_native: fn(u128, u128) -> u128,
}

macro_rules! arithmetic {
    ($name:literal, [$($register:literal),+], [$($memory:literal),+]) => {{
        fn register_native(source: u128, destination: u128) -> u128 {
            let source = source.to_le_bytes();
            let mut output = destination.to_le_bytes();
            // SAFETY: SSE2 is part of the x86-64 baseline. The block reads
            // 16 bytes of `source` and 16 of `output`, writes 16 bytes of
            // `output`, and declares the two vector registers it changes.
            unsafe {
                asm!(
                    "movdqu xmm0, xmmword ptr [{source}]",
                    "movdqu xmm1, xmmword ptr [{output}]",
                    concat!(".byte ", stringify!($($register),+)),
                    "movdqu xmmword ptr [{output}], xmm1",
                    source = in(reg) source.as_ptr(),
                    output = in(reg) output.as_mut_ptr(),
                    out("xmm0") _,
                    out("xmm1") _,
                    options(nostack),
                );
            }
            u128::from_le_bytes(output)
        }
        fn memory_native(source: u128, destination: u128) -> u128 {
            let source = Operand(source.to_le_bytes());
            let mut output = destination.to_le_bytes();
            // SAFETY: as above; the instruction reads the 16 bytes RCX
            // points to, which `Operand` aligns to 16.
            unsafe {
                asm!(
                    "movdqu xmm1, xmmword ptr [{output}]",
                    concat!(".byte ", stringify!($($memory),+)),
                    "movdqu xmmword ptr [{output}], xmm1",
                    in("rcx") source.0.as_ptr(),
                    output = in(reg) output.as_mut_ptr(),
                    out("xmm1") _,
                    options(nostack),
                );
            }
            u128::from_le_bytes(output)
        }
        Arithmetic {
            name: $name,
            register_bytes: &[$($register),+],
            memory_bytes: &[$($memory),+],
            register_native,
            memory_native,
        }
    }};
}

fn arithmetic() -> Vec<Arithmetic> {
    vec![
        arithmetic!("addps", [0x0f, 0x58, 0xc8], [0x0f, 0x58, 0x09]),
        arithmetic!("addpd", [0x66, 0x0f, 0x58, 0xc8], [0x66, 0x0f, 0x58, 0x09]),
        arithmetic!("subps", [0x0f, 0x5c, 0xc8], [0x0f, 0x5c, 0x09]),
        arithmetic!("subpd", [0x66, 0x0f, 0x5c, 0xc8], [0x66, 0x0f, 0x5c, 0x09]),
        arithmetic!("mulps", [0x0f, 0x59, 0xc8], [0x0f, 0x59, 0x09]),
        arithmetic!("mulpd", [0x66, 0x0f, 0x59, 0xc8], [0x66, 0x0f, 0x59, 0x09]),
        arithmetic!("divps", [0x0f, 0x5e, 0xc8], [0x0f, 0x5e, 0x09]),
        arithmetic!("divpd", [0x66, 0x0f, 0x5e, 0xc8], [0x66, 0x0f, 0x5e, 0x09]),
        arithmetic!("minps", [0x0f, 0x5d, 0xc8], [0x0f, 0x5d, 0x09]),
        arithmetic!("minpd", [0x66, 0x0f, 0x5d, 0xc8], [0x66, 0x0f, 0x5d, 0x09]),
        arithmetic!("maxps", [0x0f, 0x5f, 0xc8], [0x0f, 0x5f, 0x09]),
        arithmetic!("maxpd", [0x66, 0x0f, 0x5f, 0xc8], [0x66, 0x0f, 0x5f, 0x09]),
        // The square roots read only the source; XMM1's lanes must all go.
        arithmetic!("sqrtps", [0x0f, 0x51, 0xc8], [0x0f, 0x51, 0x09]),
        arithmetic!("sqrtpd", [0x66, 0x0f, 0x51, 0xc8], [0x66, 0x0f, 0x51, 0x09]),
    ]
}

/// Pairs of the conversion inputs: each with itself, with a rotated
/// partner and with that partner's lanes swapped, so that NaNs, zeros of
/// both signs, infinities and subnormals meet each other in both operand
/// positions.
fn pairs() -> Vec<(u128, u128)> {
    let inputs = inputs();
    let count = inputs.len();
    let mut pairs = Vec::new();
    for (index, &input) in inputs.iter().enumerate() {
        let partner = inputs[(index * 7 + 3) % count];
        pairs.push((input, input));
        pairs.push((input, partner));
        pairs.push((partner.rotate_left(64), input));
        pairs.push((input, partner.rotate_left(32)));
    }
    pairs
}

#[test]
fn packed_arithmetic_matches_the_host_processor() {
    use iced_x86::{Decoder, DecoderOptions};
    let pairs = pairs();
    let mut compared = 0;
    for operation in arithmetic() {
        for bytes in [operation.register_bytes, operation.memory_bytes] {
            let instruction = Decoder::with_ip(64, bytes, TEXT, DecoderOptions::NONE).decode();
            assert_eq!(instruction.len(), bytes.len(), "{}", operation.name);
            assert_eq!(
                format!("{:?}", instruction.mnemonic()).to_ascii_lowercase(),
                operation.name
            );
        }
        let register = open(
            &format!("emu-native-{}-register", operation.name),
            &pe(&register_form(operation.register_bytes)),
        );
        let memory = open(
            &format!("emu-native-{}-memory", operation.name),
            &pe(&memory_form(operation.memory_bytes)),
        );
        for &(source, destination) in &pairs {
            let expected = (operation.register_native)(source, destination);
            assert_eq!(
                (operation.memory_native)(source, destination),
                expected,
                "{}: the host's two forms differ for {source:#034x}, {destination:#034x}",
                operation.name
            );
            for (form, fixture) in [("register", &register), ("memory", &memory)] {
                let actual = emulated_pair(fixture, source, destination);
                assert_eq!(
                    actual, expected,
                    "{} ({form} form) of {destination:#034x} with {source:#034x}: emulator {actual:#034x}, host {expected:#034x}",
                    operation.name
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 14 * 2 * pairs.len());
    // A hand-checked anchor, independent of the emulator: mulpd of
    // (2, 3) by (5, -0.5) is (10, -1.5).
    let lanes =
        |low: f64, high: f64| u128::from(low.to_bits()) | (u128::from(high.to_bits()) << 64);
    assert_eq!(
        (arithmetic()[5].register_native)(lanes(5.0, -0.5), lanes(2.0, 3.0)),
        lanes(10.0, -1.5)
    );
}
