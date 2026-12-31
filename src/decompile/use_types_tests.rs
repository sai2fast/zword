//! The use-types layer (`PassSet::USE_TYPES`, profile bit 37): each case is
//! an ELF x86-64 function given by its instruction bytes (some calling
//! library functions through their PLT entries, whose prototypes are the
//! embedded database's rows), printed under the dispatcher before the layer
//! and under `current()`. The expected text is worked out from the listing beside
//! the case: what C computes from the new text is the value the old text
//! states.

use super::calls::{Callee, CalleeSource, Prototype};
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::protos;
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1000;
const RET: &[u8] = &[0xc3];
const ERRNO: u64 = 0x9000;
const FCHDIR: u64 = 0x9010;

/// PLT entries of libc functions, by address.
struct Plt;

impl Plt {
    fn named(address: u64) -> Option<&'static str> {
        match address {
            ERRNO => Some("__errno_location"),
            FCHDIR => Some("fchdir"),
            _ => None,
        }
    }
}

impl CalleeSource for Plt {
    fn name(&self, address: u64) -> Option<String> {
        Self::named(address).map(str::to_owned)
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        let family = protos::Family::for_format("elf")?;
        let found = protos::lookup(family, None, Self::named(address)?)?;
        super::callees::convert(found.prototype, "elf", "x86_64")
    }
}

/// `call rel32` at `address` to `target`.
fn call(address: u64, target: u64) -> Vec<u8> {
    let rel = (target as i64 - (address as i64 + 5)) as i32;
    let mut bytes = vec![0xe8];
    bytes.extend_from_slice(&rel.to_le_bytes());
    bytes
}

/// One block of instruction bytes from `ENTRY`: a call first, to `target`,
/// when there is one.
fn block(target: Option<u64>, rest: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = "elf".to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets = target.into_iter().collect();
    let template = graph.blocks[0].instructions[0].clone();
    let first = target.map(|target| call(ENTRY, target));
    let mut instructions: Vec<&[u8]> = first.iter().map(Vec::as_slice).collect();
    instructions.extend_from_slice(rest);
    let mut records = Vec::new();
    let mut address = ENTRY;
    for (index, bytes) in instructions.iter().enumerate() {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(bytes);
        let calls = index == 0 && target.is_some();
        record.flow = if calls { "call" } else { "next" }.into();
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
    let side = GraphSideInfo::for_semantics(graph, selected, &Plt);
    native(ir, side, selected, &options, &Plt)
}

/// The text before the layer and with it.
fn texts(target: u64, rest: &[&[u8]]) -> (String, String) {
    texts_of(block(Some(target), rest))
}

fn texts_of(graph: FunctionGraph) -> (String, String) {
    let before = run_with(&graph, profile::before_use_types());
    let after = run_with(&graph, profile::current());
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| candidate.trim() == line),
        "missing `{line}` in:\n{text}"
    );
}

#[test]
fn the_layer_is_bit_37_over_return_types() {
    let before = profile::before_use_types();
    let now = profile::with_use_types(before);
    assert_eq!(now, profile::before_mba_add());
    assert_eq!(profile::before_pair_results(), profile::with_mba_add(now));
    assert_eq!(
        profile::before_valid_c(),
        profile::with_pair_results(profile::with_mba_add(now))
    );
    assert_eq!(
        profile::before_source_structure(),
        profile::with_valid_c(profile::with_pair_results(profile::with_mba_add(now)))
    );
    assert_eq!(
        profile::before_source_returns(),
        profile::with_source_structure(profile::with_valid_c(profile::with_pair_results(
            profile::with_mba_add(now)
        )))
    );
    assert_eq!(
        profile::before_unoptimized_switches(),
        profile::with_source_returns(profile::with_source_structure(profile::with_valid_c(
            profile::with_pair_results(profile::with_mba_add(now))
        )))
    );
    assert_eq!(
        profile::before_mba_carry_add(),
        profile::with_unoptimized_switches(profile::with_source_returns(
            profile::with_source_structure(profile::with_valid_c(profile::with_pair_results(
                profile::with_mba_add(now)
            )))
        ))
    );
    assert_eq!(
        profile::before_loads_read_once(),
        profile::with_mba_carry_add(profile::before_mba_carry_add())
    );
    assert_eq!(
        profile::before_explicit_operands(),
        profile::with_loads_read_once(profile::before_loads_read_once())
    );
    assert_eq!(
        profile::before_called_starts(),
        profile::with_explicit_operands(profile::before_explicit_operands())
    );
    assert_eq!(
        profile::before_entry_spill_types(),
        profile::with_called_starts(profile::before_called_starts())
    );
    assert_eq!(
        profile::before_source_expressions(),
        profile::with_entry_spill_types(profile::before_entry_spill_types())
    );
    assert_eq!(
        profile::before_unwind_parts(),
        profile::with_source_expressions(profile::before_source_expressions())
    );
    assert_eq!(
        profile::before_call_boundaries(),
        profile::with_unwind_parts(profile::before_unwind_parts())
    );
    assert_eq!(
        profile::before_current_signature_reads(),
        profile::with_call_boundaries(profile::before_call_boundaries())
    );
    assert_eq!(
        profile::before_floats_and_saves(),
        profile::with_current_signature_reads(profile::before_current_signature_reads())
    );
    assert_eq!(
        profile::before_source_conditions(),
        profile::with_floats_and_saves(profile::before_floats_and_saves())
    );
    assert_eq!(
        profile::before_same_callee_answers(),
        profile::with_source_conditions(profile::before_source_conditions())
    );
    // The same-answers layer (bit 56) applies over it.
    assert_eq!(
        profile::before_arm32_tail_entries(),
        profile::with_same_callee_answers(profile::before_same_callee_answers())
    );
    assert_eq!(now.id, before.id | (1 << 37));
    assert!(now.has_use_types() && !before.has_use_types());
    assert!(now.has_return_types() && now.has_cast_types());
    assert_eq!(profile::profile(now.id), Some(now));
    assert_eq!(profile::without_use_types(now), before);
    assert_eq!(profile::profile(before.id), Some(before));
}

#[test]
fn a_store_through_errno_location_keeps_its_cast() {
    // call __errno_location; mov dword [rax], 0x22; xor eax, eax; ret. A
    // reader compiling the text reads a call's whole register
    // (`include/zword.h`): the result is no `int *` there, so the cast stays.
    let (before, after) = texts(
        ERRNO,
        &[&[0xc7, 0x00, 0x22, 0x00, 0x00, 0x00], &[0x31, 0xc0], RET],
    );
    println!(
        "{before}
----
{after}"
    );
    has(&before, "*(uint32_t*)__errno_location() = 0x22;");
    assert_eq!(before, after);
}

#[test]
fn an_int_result_keeps_its_cast() {
    // call fchdir; cmp eax, 0; setl al; movzx eax, al; ret. The prototype
    // returns `int`, but the text's call is its whole register: the signed
    // comparison keeps its cast.
    let graph = block(
        Some(FCHDIR),
        &[
            &[0x83, 0xf8, 0x00],
            &[0x0f, 0x9c, 0xc0],
            &[0x0f, 0xb6, 0xc0],
            RET,
        ],
    );
    let previous = run_with(&graph, profile::before_prototype_widths());
    let (before, current) = texts_of(graph);
    assert!(before.contains("(int32_t)fchdir(rdi) < 0"), "{before}");
    assert_eq!(before, previous.decompilation.text());
    // The fixed prototype changes only the input declaration. Check the
    // entire function, including the result cast, under both profiles.
    assert!(before.contains("uint64_t rdi"), "{before}");
    assert_eq!(current, before.replacen("uint64_t rdi", "uint32_t rdi", 1));
}

#[test]
fn a_parameter_compared_as_signed_is_int32() {
    // cmp edi, 0; setl al; movzx eax, al; ret. Every read of edi is a
    // signed comparison: `int32_t rdi` holds the same 32 bits.
    let (before, after) = texts_of(block(
        None,
        &[
            &[0x83, 0xff, 0x00],
            &[0x0f, 0x9c, 0xc0],
            &[0x0f, 0xb6, 0xc0],
            RET,
        ],
    ));
    println!(
        "{before}
----
{after}"
    );
    assert!(before.contains("uint32_t rdi"), "{before}");
    assert!(before.contains("(int32_t)rdi < 0"), "{before}");
    assert!(after.contains("int32_t rdi)"), "{after}");
    assert!(!after.contains("uint32_t rdi"), "{after}");
    assert!(after.contains("rdi < 0"), "{after}");
    assert!(!after.contains("(int32_t)"), "{after}");
}

#[test]
fn a_signed_parameter_compared_for_equality_needs_no_cast() {
    // cmp edi, 0; setl al; cmp edi, esi; sete cl; and al, cl;
    // movzx eax, al; ret. The equality compares the same bits as the
    // `uint32_t` it was.
    let (before, after) = texts_of(block(
        None,
        &[
            &[0x83, 0xff, 0x00],
            &[0x0f, 0x9c, 0xc0],
            &[0x39, 0xf7],
            &[0x0f, 0x94, 0xc1],
            &[0x20, 0xc8],
            &[0x0f, 0xb6, 0xc0],
            RET,
        ],
    ));
    println!(
        "{before}
----
{after}"
    );
    assert!(before.contains("(int32_t)rdi"), "{before}");
    assert!(after.contains("int32_t rdi"), "{after}");
    assert!(!after.contains("(int32_t)"), "{after}");
    assert!(!after.contains("(uint32_t)rdi"), "{after}");
}

#[test]
fn a_parameter_also_compared_as_unsigned_stays_unsigned() {
    // cmp edi, 0; setl al; cmp edi, 5; setb cl; and al, cl; movzx eax, al;
    // ret. The unsigned comparison reads edi as unsigned: no change.
    let (before, after) = texts_of(block(
        None,
        &[
            &[0x83, 0xff, 0x00],
            &[0x0f, 0x9c, 0xc0],
            &[0x83, 0xff, 0x05],
            &[0x0f, 0x92, 0xc1],
            &[0x20, 0xc8],
            &[0x0f, 0xb6, 0xc0],
            RET,
        ],
    ));
    println!(
        "{before}
----
{after}"
    );
    assert_eq!(before, after);
}

#[test]
fn an_arithmetic_shift_given_to_a_wider_unsigned_destination_needs_no_widening() {
    // mov eax, edi; sar eax, 31; ret. The 32-bit result is zero-extended
    // into rax; `(uint32_t)(rdi >> 31)` is already a `uint32_t`, which the
    // `uint64_t` return converts by the same zero extension. The shift is
    // the only read of edi, a signed one: `int32_t rdi`, shifted as it is.
    let (before, after) = texts_of(block(None, &[&[0x89, 0xf8], &[0xc1, 0xf8, 0x1f], RET]));
    println!(
        "{before}
----
{after}"
    );
    assert!(
        before.contains("return (uint64_t)(uint32_t)((int32_t)rdi >> 31);"),
        "{before}"
    );
    assert!(after.contains("sub_1000(int32_t rdi)"), "{after}");
    has(&after, "return (uint32_t)(rdi >> 31);");
}

#[test]
fn a_bit_field_given_to_a_wider_unsigned_destination_needs_no_widening() {
    // mov eax, edi; movzx eax, ah; ret. Bits 8 to 15 of rdi, zero-extended:
    // `(uint8_t)(rdi >> 8)` is already a `uint8_t`.
    let (before, after) = texts_of(block(None, &[&[0x89, 0xf8], &[0x0f, 0xb6, 0xc4], RET]));
    println!(
        "{before}
----
{after}"
    );
    assert!(
        before.contains("return (uint64_t)(uint8_t)(rdi >> 8);"),
        "{before}"
    );
    has(&after, "return (uint8_t)(rdi >> 8);");
}

#[test]
fn an_arithmetic_shift_sign_extended_keeps_its_casts() {
    // mov eax, edi; sar eax, 31; cdqe; ret. A sign extension is no unsigned
    // widening: the text keeps both casts of the extension. Only the shift
    // changes: it is the one read of edi, a signed one, so `int32_t rdi` is
    // shifted as it is.
    let (before, after) = texts_of(block(
        None,
        &[&[0x89, 0xf8], &[0xc1, 0xf8, 0x1f], &[0x48, 0x98], RET],
    ));
    println!(
        "{before}
----
{after}"
    );
    assert_eq!(
        before,
        "uint64_t sub_1000(uint32_t rdi) {
    return (int32_t)(uint32_t)((int32_t)rdi >> 31);
}"
    );
    assert_eq!(
        after,
        "uint64_t sub_1000(int32_t rdi) {
    return (int32_t)(uint32_t)(rdi >> 31);
}"
    );
}
