//! The array-types layer (`PassSet::ARRAY_TYPES`, profile bit 33): each
//! case is a PE32+ x86-64 function given by its instruction bytes, printed
//! under the dispatcher before the layer and under `current()`. The
//! expected text is worked out from the listing beside the case: what C
//! computes from the new text is the value the old text states.

use super::calls::NoCallees;
use super::library_types::known::{self, AbiLayouts};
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
    let before = run_with(&graph, profile::before_array_types());
    let after = run_with(&graph, profile::current());
    assert!(after.profile.has_array_types());
    assert!(!before.profile.has_array_types());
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
fn an_index_scaled_by_the_element_size_is_a_subscript() {
    // mov eax, [rcx+rdx*4]; ret
    let (before, after) = texts(&[&[0x8b, 0x04, 0x91], RET]);
    assert!(before.contains("*(uint32_t*)(rcx + rdx * 4)"), "{before}");
    // `rcx[rdx]` of a `uint32_t *` is the 32 bits at `rcx + rdx * 4`.
    has(
        &after,
        "uint64_t sub_140001000(uint32_t *rcx, uint64_t rdx) {",
    );
    has(&after, "return rcx[rdx];");
}

#[test]
fn an_index_scaled_by_another_size_is_no_subscript() {
    // mov eax, [rcx+rdx*8]; ret: 32 bits at a stride of 8 bytes.
    let (before, after) = texts(&[&[0x8b, 0x04, 0xd1], RET]);
    assert_eq!(before, after);
    assert!(!after.contains("rcx[rdx]"), "{after}");
}

#[test]
fn a_global_holding_a_typed_pointer_is_declared_that_pointer() {
    // mov rax, [0x3000]; mov [r9], r10; movzx r8d, word [rax+rcx*2];
    // movzx eax, word [rax+rdx*2]; add eax, r8d; ret. The store between
    // keeps the loaded pointer in a variable.
    let (before, after) = texts(&[
        &[0x48, 0x8b, 0x04, 0x25, 0x00, 0x30, 0x00, 0x00],
        &[0x4d, 0x89, 0x11],
        &[0x44, 0x0f, 0xb7, 0x04, 0x48],
        &[0x0f, 0xb7, 0x04, 0x50],
        &[0x44, 0x01, 0xc0],
        RET,
    ]);
    assert!(before.contains("extern uint64_t g_3000;"), "{before}");
    // The global is only ever loaded as the pointer: it is declared one,
    // and its element is read by subscript.
    has(&after, "extern uint16_t *g_3000;");
    assert!(after.contains("[rcx]"), "{after}");
    assert!(!after.contains("uint16_t **"), "{after}");
}

#[test]
fn a_global_also_stored_keeps_its_integer_declaration() {
    // mov rax, [0x3000]; movzx r8d, word [rax+rcx*2];
    // movzx eax, word [rax+rdx*2]; add eax, r8d; mov [0x3000], r9; ret
    let (_, after) = texts(&[
        &[0x48, 0x8b, 0x04, 0x25, 0x00, 0x30, 0x00, 0x00],
        &[0x44, 0x0f, 0xb7, 0x04, 0x48],
        &[0x0f, 0xb7, 0x04, 0x50],
        &[0x44, 0x01, 0xc0],
        &[0x4c, 0x89, 0x0c, 0x25, 0x00, 0x30, 0x00, 0x00],
        RET,
    ]);
    assert!(after.contains("g_3000"), "{after}");
    assert!(!after.contains("uint16_t *g_3000"), "{after}");
}

#[test]
fn a_fixed_address_indexed_by_its_element_size_is_an_array() {
    // mov rax, [rcx*8 + 0x3000]; ret
    let (before, after) = texts(&[&[0x48, 0x8b, 0x04, 0xcd, 0x00, 0x30, 0x00, 0x00], RET]);
    assert!(
        before.contains("*(uint64_t*)(rcx * 8 + 0x3000)"),
        "{before}"
    );
    // `g_3000[rcx]` is the 64 bits at `0x3000 + rcx * 8`.
    has(&after, "extern uint64_t g_3000[];");
    has(&after, "return g_3000[rcx];");
}

#[test]
fn another_global_within_the_extent_leaves_no_array() {
    // mov rax, [rcx*8 + 0x3000]; add rax, [0x3008]; ret: the global at
    // 0x3008 could be an element of the same memory.
    let (_, after) = texts(&[
        &[0x48, 0x8b, 0x04, 0xcd, 0x00, 0x30, 0x00, 0x00],
        &[0x48, 0x03, 0x04, 0x25, 0x08, 0x30, 0x00, 0x00],
        RET,
    ]);
    assert!(!after.contains("g_3000["), "{after}");
}

#[test]
fn layouts_are_held_per_target_and_fit_their_sizes() {
    assert_eq!(
        AbiLayouts::for_image("elf", "x86_64"),
        Some(AbiLayouts::LinuxX64)
    );
    assert_eq!(
        AbiLayouts::for_image("elf", "aarch64"),
        Some(AbiLayouts::LinuxArm64)
    );
    assert_eq!(
        AbiLayouts::for_image("pe", "x86_64"),
        Some(AbiLayouts::Windows64)
    );
    // Darwin lays `passwd` and `stat` out otherwise; 32-bit targets too.
    assert_eq!(AbiLayouts::for_image("macho", "arm64"), None);
    assert_eq!(AbiLayouts::for_image("pe", "x86"), None);
    // LP64 Linux has no Win32 layouts, Windows no libc ones.
    assert!(known::layout_for_target("passwd", AbiLayouts::Windows64).is_none());
    assert!(known::layout_for_target("_OBJECT_ATTRIBUTES", AbiLayouts::LinuxX64).is_none());
    // `struct stat` differs between the two Linux ports.
    let x64 = known::layout_for_target("stat", AbiLayouts::LinuxX64).unwrap();
    let arm64 = known::layout_for_target("stat", AbiLayouts::LinuxArm64).unwrap();
    assert_eq!((x64.size, arm64.size), (144, 128));
    let mode = |layout: &known::Layout| {
        layout
            .fields
            .iter()
            .find(|field| field.name == "st_mode")
            .map(|field| field.offset)
    };
    assert_eq!((mode(x64), mode(arm64)), (Some(24), Some(16)));
    let passwd = known::layout_for_target("passwd", AbiLayouts::LinuxX64).unwrap();
    assert_eq!(passwd.size, 48);
    // Every field is naturally aligned and inside the structure.
    for target in [
        AbiLayouts::LinuxX64,
        AbiLayouts::LinuxArm64,
        AbiLayouts::Windows64,
    ] {
        for tag in [
            "passwd",
            "group",
            "tm",
            "timespec",
            "timeval",
            "stat",
            "_OBJECT_ATTRIBUTES",
            "_IO_STATUS_BLOCK",
            "_LIST_ENTRY",
            "_CLIENT_ID",
            "_RTL_BITMAP",
            "_RTL_CRITICAL_SECTION",
        ] {
            let Some(layout) = known::layout_for_target(tag, target) else {
                continue;
            };
            for field in layout.fields {
                let bytes = match field.ty {
                    known::K::U(_, bytes) | known::K::S(_, bytes) => u32::from(bytes),
                    known::K::P(..) => 8,
                };
                assert_eq!(field.offset % bytes, 0, "{tag}.{}", field.name);
                assert!(field.offset + bytes <= layout.size, "{tag}.{}", field.name);
            }
        }
    }
    let attributes = known::layout_for_target("_OBJECT_ATTRIBUTES", AbiLayouts::Windows64).unwrap();
    assert_eq!(attributes.size, 0x30);
}

#[test]
fn a_global_array_is_one_entity_at_its_base() {
    // mov rax, [rcx*8 + 0x3000]; ret
    let graph = block(&[&[0x48, 0x8b, 0x04, 0xcd, 0x00, 0x30, 0x00, 0x00], RET]);
    let output = run_with(&graph, profile::current());
    for (text, entity) in super::emit_text_inferred_tests::global_tokens(&output, 2) {
        assert_eq!(text, "g_3000");
        assert_eq!(
            entity,
            Some(super::tokens::EntityRef::Address { address: 0x3000 })
        );
    }
}
