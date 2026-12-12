//! The field-types layer (`PassSet::FIELD_TYPES`, profile bit 46): each
//! case is a PE32+ x86-64 function given by its instruction bytes, decoded
//! and lifted through the whole pipeline, printed under the dispatcher
//! before the layer and under `current()`. The expected text is worked out
//! from the listing beside the case: what C computes from the new text is
//! the value the old text states.

use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind};

use super::calls::{Callee, CalleeSource, Prototype};
use super::literals::{LiteralSource, StringWindow};
use super::names::AddressName;
use super::pipeline::{self, Context};
use super::profile::{self, SemanticProfile};
use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
};

const ENTRY: u64 = 0x1_4000_1000;
/// The image's writable data, `[start, end)`.
const DATA: (u64, u64) = (0x1_4000_3000, 0x1_4000_4000);

/// An image with a mapped data section, optional data symbols `[start, end)`
/// and optional library functions resolved through the embedded prototype table.
#[derive(Default)]
struct Image {
    format: &'static str,
    data_symbols: Vec<(u64, u64, &'static str)>,
    functions: Vec<(u64, &'static str)>,
}

impl Image {
    fn pe() -> Self {
        Self {
            format: "pe",
            ..Self::default()
        }
    }

    fn elf() -> Self {
        Self {
            format: "elf",
            ..Self::default()
        }
    }
}

impl CalleeSource for Image {
    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<AddressName> {
        (DATA.0..DATA.1)
            .contains(&address)
            .then_some(AddressName::Data)
    }

    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .iter()
            .find(|&&(start, _)| start == address)
            .map(|&(_, name)| name.to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        let &(_, name) = self
            .functions
            .iter()
            .find(|&&(start, _)| start == address)?;
        let family = super::protos::Family::for_format(self.format)?;
        let found = super::protos::lookup(family, None, name)?;
        super::callees::convert(found.prototype, self.format, "x86_64")
    }
}

impl LiteralSource for Image {
    fn string_window(&self, _address: u64, _max: usize) -> Option<StringWindow> {
        None
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        self.data_symbols
            .iter()
            .find(|&&(start, end, _)| (start..end).contains(&address))
            .map(|&(start, _, name)| (start, name.to_owned()))
    }
}

/// A complete x86-64 graph: each block is its start, its code and
/// its successors, the first block the entry.
fn graph_with(
    format: &str,
    blocks: &[(u64, &[u8], &[u64])],
    call_targets: &[u64],
) -> FunctionGraph {
    let mut decoded = Vec::new();
    for &(start, code, successors) in blocks {
        let mut decoder = Decoder::with_ip(64, code, start, DecoderOptions::NONE);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            let position = decoder.position();
            let instruction = decoder.decode();
            assert!(!instruction.is_invalid(), "invalid code at {start:#x}");
            let bytes = &code[position..position + instruction.len()];
            let flow = match instruction.flow_control() {
                FlowControl::Next => "next",
                FlowControl::Call => "call",
                FlowControl::Return => "return",
                FlowControl::UnconditionalBranch => "branch",
                FlowControl::ConditionalBranch => "conditional_branch",
                other => panic!("unexpected flow {other:?}"),
            };
            let mut targets = Vec::new();
            if instruction.flow_control() == FlowControl::ConditionalBranch {
                assert_eq!(instruction.op0_kind(), OpKind::NearBranch64);
                targets.push(instruction.near_branch_target());
                targets.push(instruction.next_ip());
            }
            instructions.push(InstructionRecord {
                address: instruction.ip(),
                size: instruction.len() as u32,
                bytes: crate::analysis::RecordBytes::new(&bytes),
                text: instruction.to_string(),
                flow: flow.into(),
                successors: targets.into(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            });
        }
        decoded.push(Block {
            start,
            instructions,
            successors: successors.into(),
        });
    }
    FunctionGraph {
        schema_version: 1,
        stage: "reachable_disassembly".to_owned(),
        format: format.to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        entry: decoded[0].start,
        limits: Limits {
            max_instructions: 512,
            max_blocks: 64,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: decoded.iter().map(|block| block.instructions.len()).sum(),
        blocks: decoded,
        exception_cleanup: None,
        call_targets: call_targets.to_vec(),
        warnings: Vec::new(),
    }
}

fn graph(blocks: &[(u64, &[u8], &[u64])]) -> FunctionGraph {
    graph_with("pe", blocks, &[])
}

fn text_with(graph: &FunctionGraph, image: &Image, profile: &'static SemanticProfile) -> String {
    pipeline::run_with(graph, &Context::for_profile(profile), image)
        .decompilation
        .text()
}

fn text(graph: &FunctionGraph, profile: &'static SemanticProfile) -> String {
    text_with(graph, &Image::pe(), profile)
}

/// The text before the layer and with it.
fn texts(blocks: &[(u64, &[u8], &[u64])]) -> (String, String) {
    let graph = graph(blocks);
    assert!(profile::current().has_field_types());
    assert!(!profile::before_field_types().has_field_types());
    (
        text(&graph, profile::before_field_types()),
        text(&graph, profile::current()),
    )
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
fn an_address_of_data_is_no_element_step() {
    // movsxd rcx, edx; lea rsi, [rip+0x2016] (0x140003020, mapped data);
    // shl rcx, 5; mov [rcx+rsi+0x14], r8d; mov [rcx+rsi+0x18], r8d;
    // mov [rcx+rsi+0x1c], r9d; mov rax, rcx; ret.
    // The scaled index is also returned (`mov rax, rcx`), so it stays a
    // scaled variable rather than a struct-array index, verifying the mapped
    // data address never becomes a bogus element step (`[0x50000c0e]`).
    let code: &[u8] = &[
        0x48, 0x63, 0xca, // movsxd rcx, edx
        0x48, 0x8d, 0x35, 0x16, 0x20, 0x00, 0x00, // lea rsi, [rip+0x2016]
        0x48, 0xc1, 0xe1, 0x05, // shl rcx, 5
        0x44, 0x89, 0x44, 0x31, 0x14, // mov [rcx+rsi+0x14], r8d
        0x44, 0x89, 0x44, 0x31, 0x18, // mov [rcx+rsi+0x18], r8d
        0x44, 0x89, 0x4c, 0x31, 0x1c, // mov [rcx+rsi+0x1c], r9d
        0x48, 0x89, 0xc8, // mov rax, rcx
        0xc3, // ret
    ];
    let (before, after) = texts(&[(ENTRY, code, &[])]);
    // Before the layer the variable was a `uint32_t *` and the address of
    // the data its element number 0x50000c0e.
    assert!(before.contains("[0x50000c0e]"), "{before}");
    // The address is what the index is added to: no element of anything.
    assert!(!after.contains("[0x5000"), "{after}");
    assert!(!after.contains("uint32_t *"), "{after}");
    assert!(after.contains(" + 0x140003038) = r8;"), "{after}");
    assert!(after.contains(" + 0x14000303c) = r9;"), "{after}");
}

#[test]
fn a_structure_pointer_steps_by_its_size() {
    // test rdx, rdx; jz done;
    // loop: mov eax, [rcx+0x18]; add eax, [rcx+0x1c]; mov [rcx+0x18], eax;
    // add rcx, 0x20; dec rdx; jnz loop;
    // done: ret.
    let head: &[u8] = &[
        0x48, 0x85, 0xd2, // test rdx, rdx
        0x74, 0x12, // jz 0x140001017
    ];
    let body: &[u8] = &[
        0x8b, 0x41, 0x18, // mov eax, [rcx+0x18]
        0x03, 0x41, 0x1c, // add eax, [rcx+0x1c]
        0x89, 0x41, 0x18, // mov [rcx+0x18], eax
        0x48, 0x83, 0xc1, 0x20, // add rcx, 0x20
        0x48, 0xff, 0xca, // dec rdx
        0x75, 0xee, // jnz 0x140001005
    ];
    let done: &[u8] = &[0xc3];
    let (before, after) = texts(&[
        (ENTRY, head, &[ENTRY + 0x17, ENTRY + 5]),
        (ENTRY + 5, body, &[ENTRY + 5, ENTRY + 0x17]),
        (ENTRY + 0x17, done, &[]),
    ]);
    // Before the layer the step kept the pointer from being a structure.
    assert!(!before.contains("struct"), "{before}");
    let lines: Vec<&str> = after.lines().collect();
    assert_eq!(
        lines[..6],
        [
            "struct s_140001000_1 {",
            "    uint8_t pad_0[0x18];",
            "    uint32_t field_18;",
            "    uint32_t field_1c;",
            "};",
            "void sub_140001000(struct s_140001000_1 *rcx, uint64_t rdx) {",
        ],
        "{after}"
    );
    has(&after, "uint32_t *v3 = &v2->field_18;");
    has(&after, "*v3 = *v3 + v2->field_1c;");
    has(&after, "v2 = v2 + 1 /* 0x20 bytes */;");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn an_inline_phi_stride_steps_a_structure_pointer() {
    // Same stride when the step feeds the loop phi directly without a
    // separate variable:
    // test edx, edx; jle done; xor r8d, r8d;
    // loop: add r8d, [rcx+0x18]; add r8d, [rcx+0x1c]; dec edx; jz done;
    // add rcx, 0x20; jmp loop;
    // done: mov eax, r8d; ret.
    let head: &[u8] = &[
        0x85, 0xd2, // test edx, edx
        0x7e, 0x16, // jle done (+0x1a)
        0x45, 0x31, 0xc0, // xor r8d, r8d
    ];
    let body: &[u8] = &[
        0x44, 0x03, 0x41, 0x18, // add r8d, [rcx+0x18]
        0x44, 0x03, 0x41, 0x1c, // add r8d, [rcx+0x1c]
        0xff, 0xca, // dec edx
        0x74, 0x06, // jz done (+0x1a)
    ];
    let step: &[u8] = &[
        0x48, 0x83, 0xc1, 0x20, // add rcx, 0x20
        0xeb, 0xee, // jmp body (+7)
    ];
    let done: &[u8] = &[
        0x44, 0x89, 0xc0, // mov eax, r8d
        0xc3, // ret
    ];
    let (before, after) = texts(&[
        (ENTRY, head, &[ENTRY + 0x1a, ENTRY + 7]),
        (ENTRY + 7, body, &[ENTRY + 0x1a, ENTRY + 0x13]),
        (ENTRY + 0x13, step, &[ENTRY + 7]),
        (ENTRY + 0x1a, done, &[]),
    ]);
    assert!(!before.contains("struct"), "{before}");
    assert!(after.contains("struct s_140001000_1 {"), "{after}");
    assert!(after.contains("->field_18"), "{after}");
    assert!(after.contains("->field_1c"), "{after}");
    assert!(after.contains("+ 1 /* 0x20 bytes */;"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn a_named_data_symbol_scalar_is_printed_by_name() {
    // ELF x86-64: mov eax, [rip+0x1ffa] (0x140003000 = `counter`);
    // lea ecx, [rax+1]; mov [rip+0x1ff1], ecx; ret.
    let code: &[u8] = &[
        0x8b, 0x05, 0xfa, 0x1f, 0x00, 0x00, // mov eax, [rip+0x1ffa] -> 0x140003000
        0x8d, 0x48, 0x01, // lea ecx, [rax+1]
        0x89, 0x0d, 0xf1, 0x1f, 0x00, 0x00, // mov [rip+0x1ff1], ecx -> 0x140003000
        0xc3, // ret
    ];
    let graph = graph_with("elf", &[(ENTRY, code, &[])], &[]);
    let image = Image {
        data_symbols: vec![(0x1_4000_3000, 0x1_4000_3004, "counter")],
        ..Image::elf()
    };
    let before = text_with(&graph, &image, profile::before_field_types());
    let after = text_with(&graph, &image, profile::current());
    assert!(before.contains("*(uint32_t*)&counter"), "{before}");
    // The use-types layer keeps the data symbol's address after its name.
    has(&after, "extern uint32_t counter /* 0x140003000 */;");
    assert!(!after.contains("*(uint32_t*)&counter"), "{after}");
    assert!(after.contains("counter = "), "{after}");
}

#[test]
fn a_global_struct_array_prints_subscripts_and_fields() {
    // movsxd rcx, edx; lea rsi, [rip+0x2016] (0x140003020, mapped data);
    // shl rcx, 5; mov [rcx+rsi+0x18], r8d; mov [rcx+rsi+0x1c], r9d; ret.
    // The scaled index is kept in a variable unscaled for the struct array.
    let code: &[u8] = &[
        0x48, 0x63, 0xca, // movsxd rcx, edx
        0x48, 0x8d, 0x35, 0x16, 0x20, 0x00, 0x00, // lea rsi, [rip+0x2016]
        0x48, 0xc1, 0xe1, 0x05, // shl rcx, 5
        0x44, 0x89, 0x44, 0x31, 0x18, // mov [rcx+rsi+0x18], r8d
        0x44, 0x89, 0x4c, 0x31, 0x1c, // mov [rcx+rsi+0x1c], r9d
        0xc3, // ret
    ];
    let image = Image {
        data_symbols: vec![(0x1_4000_3020, 0x1_4000_3120, "entries")],
        ..Image::pe()
    };
    let graph = graph(&[(ENTRY, code, &[])]);
    let after = text_with(&graph, &image, profile::current());
    assert!(after.contains("struct s_140001000_1 {"), "{after}");
    has(&after, "uint8_t pad_0[0x18];");
    has(&after, "uint32_t field_18;");
    has(&after, "uint32_t field_1c;");
    has(&after, "extern struct s_140001000_1 entries[];");
    assert!(after.contains("entries["), "{after}");
    assert!(after.contains("].field_18 = r8;"), "{after}");
    assert!(after.contains("].field_1c = r9;"), "{after}");
    assert!(!after.contains("<< 5"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn a_generic_pointer_from_library_call_refines_to_struct() {
    // ELF x86-64: sub rsp, 8; mov r12d, esi; mov r13d, edx;
    // mov edx, 0x17; mov rsi, rdi; lea rdi, [rip+0x2007] (0x140003020 = entries);
    // call 0x140002000 (strncpy); mov [rax+0x18], r12d; mov [rax+0x1c], r13d;
    // xor eax, eax; add rsp, 8; ret.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x08, // sub rsp, 8
        0x41, 0x89, 0xf4, // mov r12d, esi
        0x41, 0x89, 0xd5, // mov r13d, edx
        0xba, 0x17, 0x00, 0x00, 0x00, // mov edx, 0x17
        0x48, 0x89, 0xfe, // mov rsi, rdi
        0x48, 0x8d, 0x3d, 0x07, 0x20, 0x00, 0x00, // lea rdi, [rip+0x2007] -> 0x140003020
        0xe8, 0xe2, 0x0f, 0x00, 0x00, // call 0x140002000
        0x44, 0x89, 0x60, 0x18, // mov [rax+0x18], r12d
        0x44, 0x89, 0x68, 0x1c, // mov [rax+0x1c], r13d
        0x31, 0xc0, // xor eax, eax
        0x48, 0x83, 0xc4, 0x08, // add rsp, 8
        0xc3, // ret
    ];
    let graph = graph_with("elf", &[(ENTRY, code, &[])], &[0x1_4000_2000]);
    let image = Image {
        data_symbols: vec![(0x1_4000_3020, 0x1_4000_3120, "entries")],
        functions: vec![(0x1_4000_2000, "strncpy")],
        ..Image::elf()
    };
    let before = text_with(&graph, &image, profile::before_field_types());
    let after = text_with(&graph, &image, profile::current());
    assert!(before.contains("char *v"), "{before}");
    assert!(before.contains("*(uint32_t*)(v"), "{before}");
    assert!(after.contains("struct s_140001000_1 {"), "{after}");
    assert!(after.contains("struct s_140001000_1 *v"), "{after}");
    assert!(after.contains("->field_18 = "), "{after}");
    assert!(after.contains("->field_1c = "), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn a_byte_pointer_loop_indexes_by_variable_steps_inline_and_compares_pointers() {
    // PE x86-64:
    // b0 (ENTRY):      xor eax, eax; cmp rdx, 2; jb done (+0x29)
    // b1 (ENTRY+8):    movzx eax, byte [rcx+rdx]; lea r8, [rcx+rdx]; mov r9, rcx
    // b2 (ENTRY+0x13): movzx edx, byte [r9]; add eax, edx;
    //                  movzx edx, byte [r9+1]; add eax, edx;
    //                  add r9, 2; cmp r9, r8; jne b2
    // b3 (ENTRY+0x29): ret
    let b0: &[u8] = &[
        0x31, 0xc0, // xor eax, eax
        0x48, 0x83, 0xfa, 0x02, // cmp rdx, 2
        0x72, 0x21, // jb ENTRY + 0x29
    ];
    let b1: &[u8] = &[
        0x0f, 0xb6, 0x04, 0x11, // movzx eax, byte [rcx + rdx]
        0x4c, 0x8d, 0x04, 0x11, // lea r8, [rcx + rdx]
        0x49, 0x89, 0xc9, // mov r9, rcx
    ];
    let b2: &[u8] = &[
        0x41, 0x0f, 0xb6, 0x11, // movzx edx, byte [r9]
        0x01, 0xd0, // add eax, edx
        0x41, 0x0f, 0xb6, 0x51, 0x01, // movzx edx, byte [r9 + 1]
        0x01, 0xd0, // add eax, edx
        0x49, 0x83, 0xc1, 0x02, // add r9, 2
        0x4d, 0x39, 0xc1, // cmp r9, r8
        0x75, 0xea, // jne ENTRY + 0x13
    ];
    let b3: &[u8] = &[0xc3];
    let (before, after) = texts(&[
        (ENTRY, b0, &[ENTRY + 8, ENTRY + 0x29]),
        (ENTRY + 8, b1, &[ENTRY + 0x13]),
        (ENTRY + 0x13, b2, &[ENTRY + 0x13, ENTRY + 0x29]),
        (ENTRY + 0x29, b3, &[]),
    ]);
    assert!(before.contains("*(uint8_t*)"), "{before}");
    assert!(after.contains("uint8_t *rcx"), "{after}");
    assert!(after.contains("rcx[rdx]"), "{after}");
    assert!(after.contains("[1]"), "{after}");
    assert!(!after.contains("*(uint8_t*)"), "{after}");
    assert!(!after.contains("(uint64_t)v"), "{after}");
}

#[test]
fn a_derived_pointer_is_not_poisoned_by_a_cast_heavy_base() {
    // PE x86-64: v1 = *rdx has 4 comparisons and a return (5 casts), while
    // v2 = phi(v1, 0) is dereferenced 4 times as uint64_t. The combined group
    // fails (4 - 5 <= 0), but v2 succeeds standalone (4 - 1 > 0).
    let b0: &[u8] = &[
        0x48, 0x8b, 0x0a, // mov rcx, [rdx]
        0x48, 0x83, 0xf9, 0xff, // cmp rcx, -1
        0x74, 0x32, // je +0x3b
    ];
    let b1: &[u8] = &[0x48, 0x83, 0xf9, 0xfe, 0x74, 0x2c]; // cmp rcx, -2; je +0x3b
    let b2: &[u8] = &[0x48, 0x83, 0xf9, 0x10, 0x74, 0x26]; // cmp rcx, 0x10; je +0x3b
    let b3: &[u8] = &[0x48, 0x83, 0xf9, 0x20, 0x74, 0x20]; // cmp rcx, 0x20; je +0x3b
    let b4: &[u8] = &[0x4d, 0x85, 0xc0, 0x74, 0x05]; // test r8, r8; je +0x25
    let b5: &[u8] = &[0x49, 0x89, 0xca, 0xeb, 0x03]; // mov r10, rcx; jmp +0x28
    let b6: &[u8] = &[0x45, 0x31, 0xd2]; // xor r10d, r10d
    let b7: &[u8] = &[
        0x49, 0x8b, 0x02, // mov rax, [r10]
        0x48, 0x83, 0xe8, 0x01, // sub rax, 1
        0x49, 0x89, 0x02, // mov [r10], rax
        0x4d, 0x8b, 0x0a, // mov r9, [r10]
        0x49, 0x01, 0xc1, // add r9, rax
        0x4d, 0x89, 0x0a, // mov [r10], r9
    ];
    let b8: &[u8] = &[0x48, 0x89, 0xc8, 0xc3]; // mov rax, rcx; ret
    let (before, after) = texts(&[
        (ENTRY, b0, &[ENTRY + 9, ENTRY + 0x3b]),
        (ENTRY + 9, b1, &[ENTRY + 0xf, ENTRY + 0x3b]),
        (ENTRY + 0xf, b2, &[ENTRY + 0x15, ENTRY + 0x3b]),
        (ENTRY + 0x15, b3, &[ENTRY + 0x1b, ENTRY + 0x3b]),
        (ENTRY + 0x1b, b4, &[ENTRY + 0x20, ENTRY + 0x25]),
        (ENTRY + 0x20, b5, &[ENTRY + 0x28]),
        (ENTRY + 0x25, b6, &[ENTRY + 0x28]),
        (ENTRY + 0x28, b7, &[ENTRY + 0x3b]),
        (ENTRY + 0x3b, b8, &[]),
    ]);
    assert!(before.contains("*(uint64_t*)v"), "{before}");
    assert!(after.contains("uint64_t *v"), "{after}");
    assert!(after.contains("(uint64_t *)v1"), "{after}");
    assert!(after.contains("*v2"), "{after}");
    assert!(!after.contains("*(uint64_t*)"), "{after}");
}

#[test]
fn a_single_offset_struct_pointer_ignores_dead_home_store() {
    // PE x86-64: mov [rsp+0x10], rdx (unread Win64 home save);
    // mov eax, [rdx+0x28]; ret.
    let code: &[u8] = &[
        0x48, 0x89, 0x54, 0x24, 0x10, // mov [rsp+0x10], rdx
        0x8b, 0x42, 0x28, // mov eax, [rdx+0x28]
        0xc3, // ret
    ];
    let (before, after) = texts(&[(ENTRY, code, &[])]);
    assert!(!before.contains("struct s_"), "{before}");
    assert!(after.contains("struct s_140001000_1 {"), "{after}");
    has(&after, "uint8_t pad_0[0x28];");
    has(&after, "uint32_t field_28;");
    assert!(after.contains("struct s_140001000_1 *rdx"), "{after}");
    assert!(after.contains("return rdx->field_28;"), "{after}");
}

#[test]
fn call_arg_constant_steps_become_field_addresses_or_keep_offset() {
    // PE x86-64: sub rsp, 0x28; mov eax, [rcx+0x10]; mov [rcx+0x14], eax;
    // mov [rcx+0x18], eax; lea rdx, [rcx+0x10] (field_10);
    // lea r8, [rcx+0x40] (non-field); call 0x140002000; add rsp, 0x28; ret.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
        0x8b, 0x41, 0x10, // mov eax, [rcx+0x10]
        0x89, 0x41, 0x14, // mov [rcx+0x14], eax
        0x89, 0x41, 0x18, // mov [rcx+0x18], eax
        0x48, 0x8d, 0x51, 0x10, // lea rdx, [rcx+0x10]
        0x4c, 0x8d, 0x41, 0x40, // lea r8, [rcx+0x40]
        0xe8, 0xe6, 0x0f, 0x00, 0x00, // call 0x140002000
        0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
        0xc3, // ret
    ];
    let graph = graph_with("pe", &[(ENTRY, code, &[])], &[0x1_4000_2000]);
    let before = text(&graph, profile::before_field_types());
    let after = text(&graph, profile::current());
    assert!(!before.contains("struct s_"), "{before}");
    assert!(after.contains("struct s_140001000_1 *rcx"), "{after}");
    assert!(after.contains("&rcx->field_10"), "{after}");
    assert!(after.contains("(uint64_t)rcx + 0x40"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn nested_pointer_fields_and_typed_scalar_pointer_fields() {
    // PE x86-64: mov rax, [rcx+0x10]; mov r8d, [rax+0x20];
    // mov r9, [rcx+0x18]; add r8d, [r9]; mov eax, r8d; ret.
    let code: &[u8] = &[
        0x48, 0x8b, 0x41, 0x10, // mov rax, [rcx+0x10]
        0x44, 0x8b, 0x40, 0x20, // mov r8d, [rax+0x20]
        0x4c, 0x8b, 0x49, 0x18, // mov r9, [rcx+0x18]
        0x45, 0x03, 0x01, // add r8d, [r9]
        0x44, 0x89, 0xc0, // mov eax, r8d
        0xc3, // ret
    ];
    let (before, after) = texts(&[(ENTRY, code, &[])]);
    assert!(before.contains("*(uint32_t*)"), "{before}");
    assert!(after.contains("struct s_140001000_2 *field_10;"), "{after}");
    assert!(after.contains("uint32_t *field_18;"), "{after}");
    assert!(after.contains("rcx->field_10->field_20"), "{after}");
    assert!(after.contains("*rcx->field_18"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn aligned_uint128_struct_field_and_frame_local() {
    // PE x86-64: sub rsp, 0x28; movups xmm0, [rcx]; movups [rsp+0x10], xmm0;
    // mov rax, [rcx+0x10]; mov [rdx+0x10], rax; movups xmm1, [rsp+0x10];
    // movups [rdx], xmm1; add rsp, 0x28; ret.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
        0x0f, 0x10, 0x01, // movups xmm0, [rcx]
        0x0f, 0x11, 0x44, 0x24, 0x10, // movups [rsp+0x10], xmm0
        0x48, 0x8b, 0x41, 0x10, // mov rax, [rcx+0x10]
        0x48, 0x89, 0x42, 0x10, // mov [rdx+0x10], rax
        0x0f, 0x10, 0x4c, 0x24, 0x10, // movups xmm1, [rsp+0x10]
        0x0f, 0x11, 0x0a, // movups [rdx], xmm1
        0x48, 0x83, 0xc4, 0x28, // add rsp, 0x28
        0xc3, // ret
    ];
    let (before, after) = texts(&[(ENTRY, code, &[])]);
    assert!(before.contains("*(uint128_t*)"), "{before}");
    has(&after, "uint128_t field_0;");
    has(&after, "uint64_t field_10;");
    has(&after, "uint128_t local_18;");
    assert!(after.contains("local_18 = rcx->field_0;"), "{after}");
    assert!(after.contains("rdx->field_0 = local_18;"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn an_escaped_frame_aggregate_recovers_a_stack_struct() {
    // PE x86-64: sub rsp, 0x38; mov [rsp+0x20], rcx; mov [rsp+0x28], edx;
    // lea rcx, [rsp+0x20]; call 0x140002000; mov eax, [rsp+0x28];
    // add rsp, 0x38; ret.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x38, // sub rsp, 0x38
        0x48, 0x89, 0x4c, 0x24, 0x20, // mov [rsp+0x20], rcx
        0x89, 0x54, 0x24, 0x28, // mov [rsp+0x28], edx
        0x48, 0x8d, 0x4c, 0x24, 0x20, // lea rcx, [rsp+0x20]
        0xe8, 0xe9, 0x0f, 0x00, 0x00, // call 0x140002000
        0x8b, 0x44, 0x24, 0x28, // mov eax, [rsp+0x28]
        0x48, 0x83, 0xc4, 0x38, // add rsp, 0x38
        0xc3, // ret
    ];
    let graph = graph_with("pe", &[(ENTRY, code, &[])], &[0x1_4000_2000]);
    let before = text(&graph, profile::before_field_types());
    let after = text(&graph, profile::current());
    assert!(before.contains("*(uint64_t*)(rsp - 0x18)"), "{before}");
    assert!(after.contains("struct s_140001000_1 {"), "{after}");
    has(&after, "struct s_140001000_1 local_18;");
    assert!(after.contains("local_18.field_0 = rcx;"), "{after}");
    assert!(after.contains("local_18.field_8 = rdx;"), "{after}");
    assert!(after.contains("sub_140002000(&local_18)"), "{after}");
    assert!(after.contains("return local_18.field_8;"), "{after}");
    assert!(!after.contains("*(uint"), "{after}");
}

#[test]
fn an_escaped_region_no_frame_object_claims_keeps_its_stack_struct() {
    // PE x86-64: sub rsp, 0x48; lea rcx, [rsp+0x28]; mov [rsp+0x20], rcx;
    // call 0x140002000; movzx eax, byte [rsp+0x38]; add rax, [rsp+0x40];
    // add rsp, 0x48; ret. The callee fills the object it is given, whose
    // address is also kept as a number; the function reads a byte and a
    // word of it. Two accesses do not make a frame object of a used
    // address (`frame_object`): the field-types structure stays.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x48, // sub rsp, 0x48
        0x48, 0x8d, 0x4c, 0x24, 0x28, // lea rcx, [rsp+0x28]
        0x48, 0x89, 0x4c, 0x24, 0x20, // mov [rsp+0x20], rcx
        0xe8, 0xed, 0x0f, 0x00, 0x00, // call 0x140002000
        0x0f, 0xb6, 0x44, 0x24, 0x38, // movzx eax, byte [rsp+0x38]
        0x48, 0x03, 0x44, 0x24, 0x40, // add rax, [rsp+0x40]
        0x48, 0x83, 0xc4, 0x48, // add rsp, 0x48
        0xc3, // ret
    ];
    let graph = graph_with("pe", &[(ENTRY, code, &[])], &[0x1_4000_2000]);
    let before = text(
        &graph,
        profile::without_use_types(profile::before_mba_add()),
    );
    let after = text(&graph, profile::current());
    let declared = |text: &str| {
        text.lines()
            .find(|line| line.trim_start().starts_with("struct s_140001000_1 local_"))
            .map(str::to_owned)
    };
    // The use-types layer finds no frame object of several fields here; the
    // field-types layer's structure stays, declared once.
    let kept = declared(&before).expect("the field-types structure");
    assert_eq!(declared(&after).as_deref(), Some(kept.as_str()), "{after}");
    assert_eq!(
        after.matches("struct s_140001000_1 local_").count(),
        1,
        "{after}"
    );
    assert!(!after.contains("*(uint8_t*)(rsp"), "{after}");
}

#[test]
fn an_escaped_region_whose_inside_is_compared_is_no_stack_struct() {
    // The case above, with `lea rdx, [rsp+0x38]; cmp rdx, rdi; sete al;
    // movzx eax, al; add al, [rsp+0x38]`: the function compares the address
    // of the byte it reads. A structure there would print that address as
    // the frame address and its byte as a field, so under the
    // use-types layer, which sees the comparison, the region stays bytes of
    // the frame as a frame object does.
    let code: &[u8] = &[
        0x48, 0x83, 0xec, 0x48, // sub rsp, 0x48
        0x48, 0x8d, 0x4c, 0x24, 0x28, // lea rcx, [rsp+0x28]
        0x48, 0x89, 0x4c, 0x24, 0x20, // mov [rsp+0x20], rcx
        0xe8, 0xed, 0x0f, 0x00, 0x00, // call 0x140002000
        0x48, 0x8d, 0x54, 0x24, 0x38, // lea rdx, [rsp+0x38]
        0x48, 0x39, 0xfa, // cmp rdx, rdi
        0x0f, 0x94, 0xc0, // sete al
        0x0f, 0xb6, 0xc0, // movzx eax, al
        0x02, 0x44, 0x24, 0x38, // add al, [rsp+0x38]
        0x48, 0x03, 0x44, 0x24, 0x40, // add rax, [rsp+0x40]
        0x48, 0x83, 0xc4, 0x48, // add rsp, 0x48
        0xc3, // ret
    ];
    let graph = graph_with("pe", &[(ENTRY, code, &[])], &[0x1_4000_2000]);
    let after = text(&graph, profile::current());
    assert!(!after.contains("struct s_140001000_1 local_"), "{after}");
}
