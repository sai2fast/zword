//! The AAPCS64 floating-point results layer (profile bit 52) over the four
//! conventions whose floating-point returns Zword renders.
//!
//! Each case is a function given by its instruction bytes. Under AAPCS64 a
//! `float` or a `double` result is in V0 (S0 or D0); under Microsoft x64 and
//! System V AMD64 it is in XMM0; under the x87 rendering of System V AMD64
//! a `long double` result is in ST0. The layer must show the AArch64 value
//! where the function leaves it for its return, and change no byte of the
//! text of the other three, nor of an AArch64 function that returns no such
//! value.

use super::calls::NoCallees;
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x10_0000;

/// AArch64 `ret`.
const RET64: u32 = 0xd65f_03c0;
/// AArch64 `bl ENTRY + 0x100 + offset`: a direct call.
const BL: u32 = 0x9400_0040;

/// One block of instructions laid out from `ENTRY` in `format` for
/// `architecture`. The last instruction returns.
fn graph(format: &str, architecture: &str, instructions: &[Vec<u8>]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = architecture.to_owned();
    graph.format = format.to_owned();
    graph.exception_cleanup = None;
    graph.call_targets.clear();
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    for (index, bytes) in instructions.iter().enumerate() {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.text = String::new();
        record.successors.clear();
        record.flow = if index + 1 == instructions.len() {
            "return"
        } else if architecture == "aarch64" && bytes[3] >> 2 == 0x25 {
            "call"
        } else {
            "next"
        }
        .into();
        address += bytes.len() as u64;
        records.push(record);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![Block {
        start: ENTRY,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

/// A little-endian AArch64 ELF function of these instruction words.
fn aarch64(words: &[u32]) -> FunctionGraph {
    let instructions: Vec<Vec<u8>> = words
        .iter()
        .map(|word| word.to_le_bytes().to_vec())
        .collect();
    graph("elf", "aarch64", &instructions)
}

/// An x86-64 function in `format` of these instructions.
fn x86_64(format: &str, instructions: &[&[u8]]) -> FunctionGraph {
    let instructions: Vec<Vec<u8>> = instructions.iter().map(|bytes| bytes.to_vec()).collect();
    graph(format, "x86_64", &instructions)
}

/// The output under the profile `dispatcher` selects for the graph.
fn run(graph: &FunctionGraph, dispatcher: &'static SemanticProfile) -> Output {
    // Compare the pre-system-float AArch64 row with its current successor.
    let selected = if graph.architecture == "aarch64" && !dispatcher.has_aapcs64_float_results() {
        let earlier = profile::for_graph(profile::pe_resource_calls(), graph);
        profile::profile(dispatcher.id - profile::base_profile_id(dispatcher.id) + earlier.id)
            .unwrap()
    } else {
        profile::for_graph(dispatcher, graph)
    };
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, &NoCallees);
    native(ir, side, selected, &options, &NoCallees)
}

/// The text with the layer (`current()`) and without it.
fn texts(graph: &FunctionGraph) -> (String, String) {
    let before = run(graph, profile::before_aapcs64_float_results());
    let after = run(graph, profile::before_recorded_answers());
    assert!(after.profile.has_aapcs64_float_results());
    assert!(!before.profile.has_aapcs64_float_results());
    (before.decompilation.text(), after.decompilation.text())
}

/// The return statement of a text.
fn return_line(text: &str) -> &str {
    text.lines()
        .map(str::trim)
        .find(|line| line.starts_with("return"))
        .unwrap_or_default()
}

/// The text without its header comments (whose profile id differs).
fn body(text: &str) -> String {
    text.lines()
        .filter(|line| !line.starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn an_aarch64_double_left_in_v0_is_what_the_return_shows() {
    // scvtf d0, w0; ret: a double made from the first argument, left in
    // D0 for the caller.
    let (before, after) = texts(&aarch64(&[0x1e62_0000, RET64]));
    assert_eq!(
        return_line(&after),
        concat!(
            "return /*double*/ (uint64_t)__aarch64_float_fixed_floating_bits64_",
            "fractional_bits0_integer_bits32_from(fpcr=fpcr, x0=x0).v0;"
        ),
        "{after}"
    );
    assert!(after.contains("/*double*/ uint64_t sub_100000("), "{after}");
    assert!(!return_line(&before).contains("double"), "{before}");
}

#[test]
fn an_aarch64_float_left_in_s0_prints_as_a_float() {
    // scvtf s0, w0; ret: a float made from the first argument, left in S0.
    let (before, after) = texts(&aarch64(&[0x1e22_0000, RET64]));
    assert!(
        return_line(&after).starts_with("return /*float*/ "),
        "{after}"
    );
    assert!(!return_line(&before).contains("float"), "{before}");
    // fmov s0, #1.0; ret: a constant is the whole register, 1.0f in its
    // low lane.
    let (before, after) = texts(&aarch64(&[0x1e2e_1000, RET64]));
    assert_eq!(return_line(&after), "return /*v0*/ 0x3f800000;", "{after}");
    assert!(after.contains("/*v0*/ uint128_t sub_100000("), "{after}");
    assert!(!return_line(&before).contains("v0"), "{before}");
}

#[test]
fn a_value_copied_through_a_kept_register_across_a_call_is_returned() {
    // scvtf d8, w0; bl; fmov d0, d8; ret: V8 keeps its value across the
    // call, and the copy into D0 is what reaches the return.
    let (before, after) = texts(&aarch64(&[0x1e62_0008, BL, 0x1e60_4100, RET64]));
    assert!(
        return_line(&after).starts_with("return /*double*/ "),
        "{after}"
    );
    assert_ne!(body(&before), body(&after));
}

#[test]
fn an_aarch64_function_without_such_a_value_keeps_its_text() {
    for (words, case) in [
        // scvtf d0, w0; fcvtzs w0, d0; ret: the integer return shows it.
        (&[0x1e62_0000, 0x1e78_0000, RET64][..], "converted back"),
        // scvtf d0, w0; str d0, [x1]; ret: the store shows it.
        (&[0x1e62_0000, 0xfd00_0020, RET64][..], "stored"),
        // scvtf d0, w0; bl; ret: an argument of the call, after which V0
        // is the callee's.
        (&[0x1e62_0000, BL, RET64][..], "passed to a call"),
        // mov w0, #0; ret: no V register is written.
        (&[0x5280_0000, RET64][..], "integer only"),
    ] {
        let (before, after) = texts(&aarch64(words));
        // Schema 60 no longer reads the overwritten destination of SCVTF.
        let expected =
            body(&before).replace("_from(fpcr=fpcr, v0=v0, x0=x0)", "_from(fpcr=fpcr, x0=x0)");
        assert_eq!(expected, body(&after), "{case}");
    }
}

#[test]
fn the_x86_64_and_x87_renderings_keep_their_text() {
    const RET: &[u8] = &[0xc3];
    for (graph, expected, case) in [
        // cvtsi2sd xmm0, ecx; ret under Microsoft x64.
        (
            x86_64("pe", &[&[0xf2, 0x0f, 0x2a, 0xc1], RET]),
            "return /*double*/ ",
            "Microsoft x64",
        ),
        // cvtsi2sd xmm0, edi; ret under System V AMD64.
        (
            x86_64("elf", &[&[0xf2, 0x0f, 0x2a, 0xc7], RET]),
            "return /*double*/ ",
            "System V AMD64",
        ),
        // fld1; ret: a long double in ST0.
        (x86_64("elf", &[&[0xd9, 0xe8], RET]), "", "x87"),
    ] {
        let (before, after) = texts(&graph);
        assert_eq!(body(&before), body(&after), "{case}");
        assert!(return_line(&after).starts_with(expected), "{case}: {after}");
    }
}
