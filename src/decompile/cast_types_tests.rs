//! The cast-types layer (`PassSet::CAST_TYPES`, profile bit 34): each case
//! is a PE32+ x86-64 function given by its instruction bytes, printed under
//! the dispatcher before the layer and under `current()`. The expected text
//! is worked out from the listing beside the case: what C computes from the
//! new text is the value the old text states.

use super::calls::NoCallees;
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1_4000_1000;
const RET: &[u8] = &[0xc3];

/// One block of instruction bytes from `ENTRY`.
fn block(instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = "pe".to_owned();
    graph.exception_cleanup = None;
    graph.call_targets.clear();
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    for bytes in instructions {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.flow = "next".into();
        record.text = String::new();
        record.successors.clear();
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

fn run_with(graph: &FunctionGraph, dispatcher: &'static SemanticProfile) -> Output {
    let selected = profile::for_graph(dispatcher, graph);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, &NoCallees);
    native(ir, side, selected, &options, &NoCallees)
}

/// The text before the layer and with it.
fn texts(instructions: &[&[u8]]) -> (String, String) {
    let graph = block(instructions);
    let before = run_with(&graph, profile::before_cast_types());
    // The layer's own text: the dispatcher of `current()` before the
    // use-types layer, which may print fewer casts still.
    let after = run_with(&graph, profile::before_use_types());
    assert!(after.profile.has_cast_types());
    assert!(!before.profile.has_cast_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| {
            candidate.split(" // ").next().unwrap_or(candidate).trim() == line
        }),
        "missing `{line}` in:\n{text}"
    );
}

#[test]
fn a_64_bit_variable_read_as_signed_is_int64() {
    // mov rax, [rcx]; mov [rdx], rax; cmp rax, 5; setl al; movzx eax, al;
    // ret. The value is stored whole and compared as a signed number.
    let (before, after) = texts(&[
        &[0x48, 0x8b, 0x01],
        &[0x48, 0x89, 0x02],
        &[0x48, 0x83, 0xf8, 0x05],
        &[0x0f, 0x9c, 0xc0],
        &[0x0f, 0xb6, 0xc0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    assert!(before.contains("(int64_t)v1 < 5"), "{before}");
    // `int64_t v1` holds the same 64 bits; the store converts them back.
    has(&after, "int64_t v1 = *rcx;");
    assert!(after.contains("v1 < 5"), "{after}");
    assert!(!after.contains("(int64_t)"), "{after}");
}

#[test]
fn a_64_bit_variable_also_added_stays_unsigned() {
    // mov rax, [rcx]; lea rdx, [rax+1]; mov [r8], rdx; cmp rax, 5; setl al;
    // movzx eax, al; ret. An addition reads it as a number too.
    let (before, after) = texts(&[
        &[0x48, 0x8b, 0x01],
        &[0x48, 0x8d, 0x50, 0x01],
        &[0x49, 0x89, 0x10],
        &[0x48, 0x83, 0xf8, 0x05],
        &[0x0f, 0x9c, 0xc0],
        &[0x0f, 0xb6, 0xc0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    let strip_storage = |listing: &str| -> String {
        listing
            .lines()
            .map(|line| line.split(" // ").next().unwrap_or(line).trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(before, strip_storage(&after));
}

#[test]
fn a_flag_set_into_zero_is_the_comparison() {
    // xor eax, eax; cmp rcx, rdx; setb al; ret: rax is 0 with the flag in
    // its low byte, which is the comparison, 0 or 1.
    let (before, after) = texts(&[&[0x31, 0xc0], &[0x48, 0x39, 0xd1], &[0x0f, 0x92, 0xc0], RET]);
    println!("{before}\n----\n{after}");
    has(&after, "return rcx < rdx;");
}

#[test]
fn a_sign_extension_idiom_returned_is_the_signed_value() {
    // mov rax, rcx; shl rax, 0x20; sar rax, 0x20; ret
    let (before, after) = texts(&[
        &[0x48, 0x89, 0xc8],
        &[0x48, 0xc1, 0xe0, 0x20],
        &[0x48, 0xc1, 0xf8, 0x20],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    has(&before, "return (uint64_t)(int32_t)rcx;");
    // The return converts `int32_t` to `uint64_t` by the same extension.
    has(&after, "return (int32_t)rcx;");
}

#[test]
fn a_narrow_unsigned_operand_of_a_signed_comparison_is_promoted() {
    // movzx eax, byte [rcx]; cmp eax, edx; setl al; movzx eax, al; ret
    let (before, after) = texts(&[
        &[0x0f, 0xb6, 0x01],
        &[0x39, 0xd0],
        &[0x0f, 0x9c, 0xc0],
        &[0x0f, 0xb6, 0xc0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    assert!(before.contains("(int32_t)*rcx < (int32_t)rdx"), "{before}");
    // C promotes the byte to a non-negative `int`.
    has(&after, "return *rcx < (int32_t)rdx;");
}

#[test]
fn a_bitwise_operation_of_32_bit_values_needs_no_widening() {
    // mov eax, [rcx]; mov edx, [rdx]; or rax, rdx; ret
    let (before, after) = texts(&[&[0x8b, 0x01], &[0x8b, 0x12], &[0x48, 0x09, 0xd0], RET]);
    println!("{before}\n----\n{after}");
    // No bit above 32 is set in either operand, so none is in the result.
    assert!(before.contains("(uint64_t)*rdx"), "{before}");
    has(&after, "return *rcx | *rdx;");
}

#[test]
fn a_32_bit_addition_widened_keeps_its_cast() {
    // mov eax, [rcx]; mov edx, [rdx]; add rax, rdx; ret: the sum may carry
    // into bit 32.
    let (before, after) = texts(&[&[0x8b, 0x01], &[0x8b, 0x12], &[0x48, 0x01, 0xd0], RET]);
    println!("{before}\n----\n{after}");
    let strip_storage = |listing: &str| -> String {
        listing
            .lines()
            .map(|line| line.split(" // ").next().unwrap_or(line).trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(before, strip_storage(&after));
}

#[test]
fn a_byte_compared_as_a_signed_byte_keeps_its_cast() {
    // cmp byte [rcx], 0; setl al; movzx eax, al; ret: the byte's top bit
    // is its sign.
    let (before, after) = texts(&[
        &[0x80, 0x39, 0x00],
        &[0x0f, 0x9c, 0xc0],
        &[0x0f, 0xb6, 0xc0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    let strip_storage = |listing: &str| -> String {
        listing
            .lines()
            .map(|line| line.split(" // ").next().unwrap_or(line).trim_end())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(before, strip_storage(&after));
    assert!(after.contains("(int8_t)"), "{after}");
}

#[test]
fn a_flag_inserted_into_a_variable_needs_no_widening() {
    // mov rax, rdx; cmp rcx, rdx; setb al; ret: the low byte of rdx is
    // replaced by the comparison, 0 or 1.
    let (before, after) = texts(&[
        &[0x48, 0x89, 0xd0],
        &[0x48, 0x39, 0xd1],
        &[0x0f, 0x92, 0xc0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    assert!(
        before.contains("| (uint64_t)(uint8_t)(rcx < rdx)"),
        "{before}"
    );
    // C converts the `int` 0 or 1 to `uint64_t` by zero extension.
    assert!(
        after.contains("& 0xffffffffffffff00) | (rcx < rdx)"),
        "{after}"
    );
}

#[test]
fn a_global_given_only_a_typed_pointer_is_declared_it() {
    // mov eax, [rcx]; add eax, [rcx+4]; mov [0x3000], rcx; ret
    let (before, after) = texts(&[
        &[0x8b, 0x01],
        &[0x03, 0x41, 0x04],
        &[0x48, 0x89, 0x0c, 0x25, 0x00, 0x30, 0x00, 0x00],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    assert!(before.contains("g_3000 = (uint64_t)rcx;"), "{before}");
    // `rcx` is a pointer to the recovered structure, and so is the global.
    has(&after, "extern struct s_140001000_1 *g_3000;");
    has(&after, "g_3000 = rcx;");
}

#[test]
fn a_global_also_given_an_integer_keeps_its_declaration() {
    // mov eax, [rcx]; add eax, [rcx+4]; mov [0x3000], rcx;
    // mov [0x3000], rdx; ret
    let (_, after) = texts(&[
        &[0x8b, 0x01],
        &[0x03, 0x41, 0x04],
        &[0x48, 0x89, 0x0c, 0x25, 0x00, 0x30, 0x00, 0x00],
        &[0x48, 0x89, 0x14, 0x25, 0x00, 0x30, 0x00, 0x00],
        RET,
    ]);
    println!("{after}");
    has(&after, "extern uint64_t g_3000;");
    has(&after, "g_3000 = (uint64_t)rcx;");
}

#[test]
fn a_difference_of_byte_pointers_returned_is_the_pointer_difference() {
    // mov al, [rcx]; mov [rdx], al; mov al, [rcx+1]; mov [rdx+1], al;
    // mov rax, rcx; sub rax, rdx; ret: both
    // are `uint8_t *`, so `rcx - rdx` counts the bytes between them.
    let (before, after) = texts(&[
        &[0x8a, 0x01],
        &[0x88, 0x02],
        &[0x8a, 0x41, 0x01],
        &[0x88, 0x42, 0x01],
        &[0x48, 0x89, 0xc8],
        &[0x48, 0x29, 0xd0],
        RET,
    ]);
    println!("{before}\n----\n{after}");
    assert!(before.contains("(uint64_t)rcx - (uint64_t)rdx"), "{before}");
    has(&after, "return rcx - rdx;");
}
