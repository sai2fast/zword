//! Declaration typing and expression folds of the use-types layer
//! (`PassSet::USE_TYPES`, profile bit 37): each case is an ELF x86-64
//! function given by its instruction bytes, printed under the dispatcher
//! before the layer and under the one before the source-expressions
//! layer. The expected text is worked out from the listing beside the
//! case: what C computes from the new text is the value the old text
//! states.

use super::calls::CalleeSource;
use super::literals::{LiteralSource, StringWindow};
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, InstructionRecord};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1000;

/// An image with named data objects: (start, size, name).
struct Image(Vec<(u64, u64, &'static str)>);

impl CalleeSource for Image {
    fn name(&self, _address: u64) -> Option<String> {
        None
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }
}

impl LiteralSource for Image {
    fn string_window(&self, _address: u64, _max: usize) -> Option<StringWindow> {
        None
    }

    fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
        self.0
            .iter()
            .find(|&&(start, size, _)| {
                address == start || (start < address && address < start + size)
            })
            .map(|&(start, _, name)| (start, name.to_owned()))
    }
}

fn record(address: u64, bytes: &[u8], flow: &str, successors: Vec<u64>) -> InstructionRecord {
    InstructionRecord {
        address,
        size: bytes.len() as u32,
        bytes: crate::analysis::RecordBytes::new(bytes),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    }
}

/// Blocks of instruction bytes laid out from `ENTRY` in order. A block ends
/// at its last instruction, which jumps (`Some(target)`, conditionally when
/// the flag is set) or returns, or falls into the next block.
fn graph(blocks: &[(&[&[u8]], Option<(u64, bool)>)]) -> FunctionGraph {
    graph_for("x86_64", blocks)
}

fn graph_for(architecture: &str, blocks: &[(&[&[u8]], Option<(u64, bool)>)]) -> FunctionGraph {
    let ret: &[u8] = if architecture == "aarch64" {
        &[0xc0, 0x03, 0x5f, 0xd6]
    } else {
        &[0xc3]
    };
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = architecture.to_owned();
    graph.format = "elf".to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets.clear();
    let mut address = ENTRY;
    let mut starts = Vec::new();
    for (code, _) in blocks {
        starts.push(address);
        address += code.iter().map(|bytes| bytes.len() as u64).sum::<u64>();
    }
    let mut out = Vec::new();
    let mut count = 0;
    for (index, (code, end)) in blocks.iter().enumerate() {
        let mut address = starts[index];
        let mut records = Vec::new();
        let next = starts.get(index + 1).copied();
        let mut successors = Vec::new();
        for (at, bytes) in code.iter().enumerate() {
            let fall = address + bytes.len() as u64;
            let last = at + 1 == code.len();
            let (flow, succ) = if !last {
                ("next", vec![fall])
            } else {
                match end {
                    Some((target, true)) => ("conditional_branch", vec![fall, *target]),
                    Some((target, false)) => ("branch", vec![*target]),
                    None if *bytes == ret => ("return", Vec::new()),
                    None => ("next", next.into_iter().collect()),
                }
            };
            if last {
                successors = succ.clone();
            }
            records.push(record(address, bytes, flow, succ));
            address = fall;
            count += 1;
        }
        out.push(Block {
            start: starts[index],
            instructions: records,
            successors: successors.into(),
        });
    }
    graph.instruction_count = count;
    graph.blocks = out;
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

fn run_with(graph: &FunctionGraph, dispatcher: &'static SemanticProfile, image: &Image) -> Output {
    let selected = profile::for_graph(dispatcher, graph);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, image);
    native(ir, side, selected, &options, image)
}

/// The text before the layer and with it.
fn texts(graph: FunctionGraph, image: &Image) -> (String, String) {
    let before = run_with(&graph, profile::before_use_types(), image);
    // The layers above use types up to the source-expressions layer,
    // which prints an `if` whose arms only set one variable as `?:`.
    let after = run_with(&graph, profile::before_source_expressions(), image);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    let (before, after) = (before.decompilation.text(), after.decompilation.text());
    println!("{before}\n----\n{after}");
    (before, after)
}

fn plain(blocks: &[(&[&[u8]], Option<(u64, bool)>)]) -> (String, String) {
    texts(graph(blocks), &Image(Vec::new()))
}

const RET: &[u8] = &[0xc3];

#[test]
fn an_arithmetic_shift_is_a_signed_read() {
    // mov eax, edi; sar eax, 3; ret. The only read of edi shifts it as a
    // signed number: `int32_t rdi` holds the same 32 bits, and C's `>>` of
    // it is the arithmetic shift.
    let (before, after) = plain(&[(&[&[0x89, 0xf8], &[0xc1, 0xf8, 0x03], RET], None)]);
    assert!(before.contains("(uint32_t)((int32_t)rdi >> 3)"), "{before}");
    assert!(after.contains("int32_t rdi)"), "{after}");
    assert!(!after.contains("uint32_t rdi"), "{after}");
    assert!(after.contains("(uint32_t)(rdi >> 3)"), "{after}");
    assert!(!after.contains("(int32_t)"), "{after}");
}

#[test]
fn an_arithmetic_shift_of_an_unsigned_read_keeps_its_cast() {
    // mov eax, edi; sar eax, 3; cmp edi, 5; setb cl; movzx ecx, cl;
    // add eax, ecx; ret. The unsigned comparison reads edi as unsigned.
    let (_, after) = plain(&[(
        &[
            &[0x89, 0xf8],
            &[0xc1, 0xf8, 0x03],
            &[0x83, 0xff, 0x05],
            &[0x0f, 0x92, 0xc1],
            &[0x0f, 0xb6, 0xc9],
            &[0x01, 0xc8],
            RET,
        ],
        None,
    )]);
    assert!(after.contains("uint32_t rdi"), "{after}");
    assert!(after.contains("(int32_t)rdi >> 3"), "{after}");
}

#[test]
fn a_pointer_to_128_bit_elements() {
    // movups xmm0, [rdi]; movups [rdi+0x10], xmm0; movups xmm1, [rdi+0x20];
    // movups [rdi+0x30], xmm1; ret. Every access is 16 bytes at a multiple
    // of 16: `uint128_t *rdi`, `rdi[1] = *rdi`.
    let (before, after) = plain(&[(
        &[
            &[0x0f, 0x10, 0x07],
            &[0x0f, 0x11, 0x47, 0x10],
            &[0x0f, 0x10, 0x4f, 0x20],
            &[0x0f, 0x11, 0x4f, 0x30],
            RET,
        ],
        None,
    )]);
    assert!(before.contains("*(uint128_t*)"), "{before}");
    assert!(after.contains("uint128_t *rdi"), "{after}");
    assert!(after.contains("rdi[1]"), "{after}");
    assert!(after.contains("rdi[3]"), "{after}");
    assert!(!after.contains("(uint128_t*)"), "{after}");
}

#[test]
fn a_128_bit_access_off_a_16_byte_multiple_keeps_the_bytes() {
    // movups xmm0, [rdi]; movups [rdi+0x8], xmm0; ret. The store is 8
    // bytes in: no element of 16 bytes is there.
    let (before, after) = plain(&[(&[&[0x0f, 0x10, 0x07], &[0x0f, 0x11, 0x47, 0x08], RET], None)]);
    assert_eq!(before, after);
}

#[test]
fn a_named_datum_joined_into_a_pointer_takes_no_cast() {
    // test edi, edi; jne B; mov edx, 0x4000 (`counter`); jmp C;
    // B: mov rdx, rsi; C: mov ecx, [rdx]; inc ecx; mov [rdx], ecx;
    // xor eax, eax; ret. The join of `&counter` and rsi is accessed only
    // at 32 bits. Typed `uint32_t *`, its two accesses need no cast, and
    // rsi, which the return keeps for the caller, needs one; `&counter` is
    // given as it is, so no cast is spent on it, and the saving now
    // outweighs the cost.
    let image = Image(vec![(0x4000, 8, "counter")]);
    let (before, after) = texts(
        graph(&[
            (&[&[0x85, 0xff], &[0x75, 0x07]], Some((0x100b, true))),
            (
                &[&[0xba, 0x00, 0x40, 0x00, 0x00], &[0xeb, 0x03]],
                Some((0x100e, false)),
            ),
            (&[&[0x48, 0x89, 0xf2]], None),
            (
                &[
                    &[0x8b, 0x0a],
                    &[0xff, 0xc1],
                    &[0x89, 0x0a],
                    &[0x31, 0xc0],
                    RET,
                ],
                None,
            ),
        ]),
        &image,
    );
    assert!(before.contains("&counter"), "{before}");
    assert!(before.contains("*(uint32_t*)"), "{before}");
    assert!(!before.contains("uint32_t *"), "{before}");
    assert!(after.contains("uint32_t *"), "{after}");
    assert!(after.contains("= &counter"), "{after}");
    assert!(!after.contains("(uint64_t)&counter"), "{after}");
    assert!(!after.contains("*(uint32_t*)"), "{after}");
}

#[test]
fn a_named_datum_past_its_start_is_no_pointer() {
    // As above with `mov edx, 0x4004`: the address 4 bytes into `counter`
    // prints `((uint64_t)&counter + 0x4)`, an integer, which still costs
    // its cast, and typing the join would save nothing.
    let image = Image(vec![(0x4000, 8, "counter")]);
    let (before, after) = texts(
        graph(&[
            (&[&[0x85, 0xff], &[0x75, 0x07]], Some((0x100b, true))),
            (
                &[&[0xba, 0x04, 0x40, 0x00, 0x00], &[0xeb, 0x03]],
                Some((0x100e, false)),
            ),
            (&[&[0x48, 0x89, 0xf2]], None),
            (
                &[
                    &[0x8b, 0x0a],
                    &[0xff, 0xc1],
                    &[0x89, 0x0a],
                    &[0x31, 0xc0],
                    RET,
                ],
                None,
            ),
        ]),
        &image,
    );
    assert_eq!(before, after);
}

#[test]
fn a_negation_of_a_negation_is_the_value() {
    // mov eax, edi; and al, 0x66; neg al; mov eax, 1; sbb edx, edx;
    // neg edx; add edx, eax; mov eax, edx; ret (ntdll's
    // `__GSHandlerCheck_SEH` flag test). `0 - (0 - x)` is x modulo 2^32.
    let (before, after) = plain(&[(
        &[
            &[0x89, 0xf8],
            &[0x24, 0x66],
            &[0xf6, 0xd8],
            &[0xb8, 0x01, 0x00, 0x00, 0x00],
            &[0x1b, 0xd2],
            &[0xf7, 0xda],
            &[0x03, 0xd0],
            &[0x89, 0xd0],
            RET,
        ],
        None,
    )]);
    assert!(before.contains("0 - (0 - "), "{before}");
    assert!(!after.contains("0 - "), "{after}");
    assert!(after.contains(" + 1"), "{after}");
}

#[test]
fn a_repeated_zero_lane_is_zero() {
    // dup v0.2d, xzr; str q0, [x0]; ret. Every lane of v0 is 0: the
    // 128-bit value stored is 0.
    let graph = graph_for(
        "aarch64",
        &[(
            &[
                &[0xe0, 0x0f, 0x08, 0x4e],
                &[0x00, 0x00, 0x80, 0x3d],
                &[0xc0, 0x03, 0x5f, 0xd6],
            ],
            None,
        )],
    );
    let (before, after) = texts(graph, &Image(Vec::new()));
    assert!(before.contains("__repeat_lane"), "{before}");
    assert!(!after.contains("__repeat_lane"), "{after}");
    assert!(after.contains("= 0;"), "{after}");
}

#[test]
fn a_named_datum_given_to_a_structure_pointer_keeps_one_cast() {
    // As the join above, with C: mov ecx, [rax]; inc ecx; mov [rax], ecx;
    // mov [rax+4], ecx; ret. Two fields make the join a structure pointer;
    // `&counter` converts to it by one cast, with no integer cast inside.
    let image = Image(vec![(0x4000, 8, "counter")]);
    let (before, after) = texts(
        graph(&[
            (&[&[0x85, 0xff], &[0x75, 0x07]], Some((0x100b, true))),
            (
                &[&[0xb8, 0x00, 0x40, 0x00, 0x00], &[0xeb, 0x03]],
                Some((0x100e, false)),
            ),
            (&[&[0x48, 0x89, 0xf0]], None),
            (
                &[
                    &[0x8b, 0x08],
                    &[0xff, 0xc1],
                    &[0x89, 0x08],
                    &[0x89, 0x48, 0x04],
                    RET,
                ],
                None,
            ),
        ]),
        &image,
    );
    assert!(
        before.contains("(struct s_1000_1 *)(uint64_t)&counter"),
        "{before}"
    );
    assert!(after.contains("= (struct s_1000_1 *)&counter"), "{after}");
}

#[test]
fn a_shifted_literal_takes_its_unsigned_suffix() {
    // mov ecx, esi; mov eax, 1; shl rax, cl; ret. `(uint64_t)1` is the
    // literal `1ull`, of the same unsigned 64-bit value.
    let (before, after) = plain(&[(
        &[
            &[0x89, 0xf1],
            &[0xb8, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0xd3, 0xe0],
            RET,
        ],
        None,
    )]);
    assert!(before.contains("(uint64_t)1 <<"), "{before}");
    assert!(after.contains("1ull << "), "{after}");
    assert!(!after.contains("(uint64_t)1"), "{after}");
}
