//! AArch64 and ARM32 instruction sequences whose pseudocode must keep the
//! role of each operand, the order of memory accesses and the kind of each
//! exit. Each case is given by its instruction bytes; the expected text is
//! worked out from the instruction, never from the output.

use super::DecompilationStatus;
use super::calls::NoCallees;
use super::pipeline::{GraphSideInfo, Output, build_options, native};
use super::profile::{self, SemanticProfile};
use super::system_float_values_tests::graph;
use crate::analysis::FunctionGraph;
use crate::ir::lift_function_for_profile;

const ENTRY: u64 = 0x1_4000_1000;
const RET: u32 = 0xd65f_03c0;

/// One block of an AArch64 ELF function.
fn a64(words: &[u32]) -> FunctionGraph {
    let instructions: Vec<Vec<u8>> = words
        .iter()
        .map(|word| word.to_le_bytes().to_vec())
        .collect();
    let bytes: Vec<&[u8]> = instructions.iter().map(Vec::as_slice).collect();
    graph("elf", "aarch64", ENTRY, &[(bytes.as_slice(), &[])])
}

/// One block of a Thumb ELF function, each instruction two or four bytes.
/// Every instruction but the last continues at the next, as the analysis
/// records it; the last is the return.
fn thumb(instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = graph("elf", "arm", 0x8000, &[(instructions, &[])]);
    graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
    let records = &mut graph.blocks[0].instructions;
    let last = records.len() - 1;
    for (index, record) in records.iter_mut().enumerate() {
        if index == last {
            record.flow = "return".into();
        } else {
            record.successors = vec![record.address + u64::from(record.size)].into();
        }
    }
    graph
}

/// The decompilation under the profile `dispatcher` selects for the graph.
fn run(graph: &FunctionGraph, dispatcher: &'static SemanticProfile) -> Output {
    let profile = profile::for_graph(dispatcher, graph);
    let options = build_options(profile);
    let ir = lift_function_for_profile(graph, profile);
    let side = GraphSideInfo::for_semantics(graph, profile, &NoCallees);
    native(ir, side, profile, &options, &NoCallees)
}

/// The text and status under `dispatcher`.
fn shown(
    graph: &FunctionGraph,
    dispatcher: &'static SemanticProfile,
) -> (String, DecompilationStatus) {
    let output = run(graph, dispatcher);
    (output.decompilation.text(), output.decompilation.status)
}

/// The complete text under the current dispatcher.
fn now(graph: &FunctionGraph) -> String {
    let (text, status) = shown(graph, profile::current());
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    text
}

fn has(text: &str, needle: &str) {
    assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
}

/// `cset w0, <cond>` (`csinc w0, wzr, wzr, <inverted cond>`).
const CSET_MI: u32 = 0x1a9f_57e0;
const CSET_EQ: u32 = 0x1a9f_17e0;

/// Finding 1. `fcmp d0, d1` and `fcmp d1, d0` compare in opposite
/// directions, `fcmp d0, #0.0` compares with zero and `fcmp d0, d0` with
/// itself, and `fcmp s0, s1` compares single precision. `cset w0, mi`
/// after `fcmp a, b` is `a < b`, which the text states as "not (`a >= b`
/// or unordered)"; `cset w0, eq` is "not (`a != b` or unordered)".
#[test]
fn a_float_comparison_prints_its_operands_in_instruction_order() {
    let d0_d1 = a64(&[0x1e61_2000, CSET_MI, RET]);
    let d1_d0 = a64(&[0x1e60_2020, CSET_MI, RET]);
    let d0_zero = a64(&[0x1e60_2008, CSET_EQ, RET]);
    let d0_d0 = a64(&[0x1e60_2000, CSET_EQ, RET]);
    let s0_s1 = a64(&[0x1e21_2000, CSET_MI, RET]);
    has(
        &now(&d0_d1),
        "return __float_uge((uint64_t)v0, (uint64_t)v1, fpcr) == 0;",
    );
    has(
        &now(&d1_d0),
        "return __float_uge((uint64_t)v1, (uint64_t)v0, fpcr) == 0;",
    );
    has(
        &now(&d0_zero),
        "return __float_une((uint64_t)v0, 0.0, fpcr) == 0;",
    );
    has(
        &now(&d0_d0),
        "return __float_une((uint64_t)v0, (uint64_t)v0, fpcr) == 0;",
    );
    has(
        &now(&s0_s1),
        "return __float_uge((uint32_t)v0, (uint32_t)v1, fpcr) == 0;",
    );
    // fcsel d0, d1, d2, mi after each direction.
    let select = |compare| a64(&[compare, 0x1e62_4c20, RET]);
    has(
        &now(&select(0x1e61_2000)),
        "__float_olt((uint64_t)v0, (uint64_t)v1, fpcr) ? (uint64_t)v1 : (uint64_t)v2",
    );
    has(
        &now(&select(0x1e60_2020)),
        "__float_olt((uint64_t)v1, (uint64_t)v0, fpcr) ? (uint64_t)v1 : (uint64_t)v2",
    );

    // Earlier profiles keep the register set in name order: the two
    // directions print alike, and so do the comparisons with zero and
    // with itself.
    let before = |graph| shown(graph, profile::before_float_compare_operands());
    let old = "return __float_uge(fpcr, v0, v1) == 0;";
    has(&before(&d0_d1).0, old);
    assert_eq!(before(&d0_d1), before(&d1_d0));
    assert_eq!(before(&d0_d1), before(&s0_s1));
    has(&before(&d0_zero).0, "return __float_une(fpcr, v0) == 0;");
    assert_eq!(before(&d0_zero), before(&d0_d0));
    assert_eq!(before(&d0_d1).1, DecompilationStatus::Complete);
}

/// `ld1 {v16.16b}, [x0]`, `ld1 {v17.16b}, [x1]`, `st1 {v17.16b}, [x0]`,
/// `st1 {v16.16b}, [x1]`: both loads run before either store.
const SWAP_LANES: [u32; 5] = [0x4c40_7010, 0x4c40_7031, 0x4c00_7011, 0x4c00_7030, RET];

/// `str x1, [x0]`, `ld1 {v16.2d}, [x0]`, `str x2, [x0]`,
/// `st1 {v16.2d}, [x3]`: the load reads what the first store wrote.
const STORE_LOAD_STORE: [u32; 5] = [0xf900_0001, 0x4c40_7c10, 0xf900_0002, 0x4c00_7c70, RET];

fn at(text: &str, needle: &str) -> usize {
    text.find(needle)
        .unwrap_or_else(|| panic!("missing {needle:?} in:\n{text}"))
}

#[test]
fn a_lane_load_is_read_before_a_later_store_to_its_memory() {
    let (text, _) = shown(&a64(&SWAP_LANES), profile::current());
    // The load of [x0] is the first thing the function does with memory:
    // it is not printed inside the store that follows the write of [x0].
    let first_store = at(&text, "__store_memory_lanes");
    assert!(
        at(&text, "__load_lanes_lane_bits8_128(x0)") < first_store,
        "{text}"
    );
    let second_store = first_store + 1 + at(&text[first_store + 1..], "__store_memory_lanes");
    let second = &text[second_store..];
    assert!(!second.contains("__load_lanes"), "{text}");

    // The profile before the layer keeps its text: the load of [x0] is
    // printed after [x0] was written.
    let (old, _) = shown(&a64(&SWAP_LANES), profile::before_lane_loads());
    assert!(
        at(&old, "__load_lanes_lane_bits8_128(x0)") > at(&old, "__store_memory_lanes"),
        "{old}"
    );
}

#[test]
fn a_store_a_lane_load_reads_is_not_hidden_as_overwritten() {
    let (text, status) = shown(&a64(&STORE_LOAD_STORE), profile::current());
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    let first = at(&text, "*(uint64_t*)x0 = x1;");
    let load = at(&text, "__load_lanes_lane_bits64_128(x0)");
    let second = at(&text, "*(uint64_t*)x0 = x2;");
    assert!(first < load && load < second, "{text}");
    assert!(!text.contains("overwritten"), "{text}");

    // Before the layer the first store is left out and the load is
    // printed after the second.
    let (old, status) = shown(&a64(&STORE_LOAD_STORE), profile::before_lane_loads());
    assert_eq!(status, DecompilationStatus::Complete, "{old}");
    has(
        &old,
        "// assumes: 1 store overwritten before any read not shown",
    );
    assert!(!old.contains("*(uint64_t*)x0 = x1;"), "{old}");
    assert!(
        at(&old, "*(uint64_t*)x0 = x2;") < at(&old, "__load_lanes_lane_bits64_128(x0)"),
        "{old}"
    );
}

/// One block of an AArch64 Mach-O function: the graphs whose FCCMP is
/// lifted (semantic bit 69).
fn a64_macho(words: &[u32]) -> FunctionGraph {
    let instructions: Vec<Vec<u8>> = words
        .iter()
        .map(|word| word.to_le_bytes().to_vec())
        .collect();
    let bytes: Vec<&[u8]> = instructions.iter().map(Vec::as_slice).collect();
    graph("macho", "aarch64", ENTRY, &[(bytes.as_slice(), &[])])
}

/// The text under the current dispatcher and under the profile before
/// `layer`, each with its status.
fn both(
    graph: &FunctionGraph,
    before: &'static SemanticProfile,
) -> ((String, DecompilationStatus), (String, DecompilationStatus)) {
    (shown(graph, profile::current()), shown(graph, before))
}

/// The register set of an effect is sorted by name; the operands of a
/// subtraction, a division or a fused multiply-add are not.
#[test]
fn a_scalar_float_operation_prints_its_operands_by_role() {
    let old = profile::before_operand_roles();
    // (instruction words, the operands in instruction order, the old text)
    let cases: [(&[u32], &str, &str); 9] = [
        // fdiv d0, d1, d2 / fdiv d0, d2, d1 / fdiv d0, d1, d1
        (
            &[0x1e62_1820, RET],
            "__aarch64_float_bits64_divide__v0(src1=v1, src2=v2, fpcr=fpcr)",
            "__aarch64_float_bits64_divide__v0(fpcr=fpcr, v1=v1, v2=v2)",
        ),
        (
            &[0x1e61_1840, RET],
            "__aarch64_float_bits64_divide__v0(src1=v2, src2=v1, fpcr=fpcr)",
            "__aarch64_float_bits64_divide__v0(fpcr=fpcr, v1=v1, v2=v2)",
        ),
        (
            &[0x1e61_1820, RET],
            "__aarch64_float_bits64_divide__v0(src1=v1, src2=v1, fpcr=fpcr)",
            "__aarch64_float_bits64_divide__v0(fpcr=fpcr, v1=v1)",
        ),
        // fsub d0, d1, d2 / fsub s0, s2, s1
        (
            &[0x1e62_3820, RET],
            "__aarch64_float_bits64_subtract__v0(src1=v1, src2=v2, fpcr=fpcr)",
            "__aarch64_float_bits64_subtract__v0(fpcr=fpcr, v1=v1, v2=v2)",
        ),
        (
            &[0x1e21_3840, RET],
            "__aarch64_float_bits32_subtract__v0(src1=v2, src2=v1, fpcr=fpcr)",
            "__aarch64_float_bits32_subtract__v0(fpcr=fpcr, v1=v1, v2=v2)",
        ),
        // fmadd d0, d1, d2, d3 (d3 + d1 * d2): Rn, Rm, Ra.
        (
            &[0x1f42_0c20, RET],
            "__aarch64_float_bits64_fused_multiply_add__v0(src1=v1, src2=v2, src3=v3, fpcr=fpcr)",
            "__aarch64_float_bits64_fused_multiply_add__v0(fpcr=fpcr, v1=v1, v2=v2, v3=v3)",
        ),
        // fmadd d0, d3, d2, d1 (d1 + d3 * d2).
        (
            &[0x1f42_0460, RET],
            "__aarch64_float_bits64_fused_multiply_add__v0(src1=v3, src2=v2, src3=v1, fpcr=fpcr)",
            "__aarch64_float_bits64_fused_multiply_add__v0(fpcr=fpcr, v1=v1, v2=v2, v3=v3)",
        ),
        // fmadd d0, d1, d1, d1.
        (
            &[0x1f41_0420, RET],
            "__aarch64_float_bits64_fused_multiply_add__v0(src1=v1, src2=v1, src3=v1, fpcr=fpcr)",
            "__aarch64_float_bits64_fused_multiply_add__v0(fpcr=fpcr, v1=v1)",
        ),
        // fmadd d0, d2, d1, d3 (d3 + d2 * d1).
        (
            &[0x1f41_0c40, RET],
            "__aarch64_float_bits64_fused_multiply_add__v0(src1=v2, src2=v1, src3=v3, fpcr=fpcr)",
            "__aarch64_float_bits64_fused_multiply_add__v0(fpcr=fpcr, v1=v1, v2=v2, v3=v3)",
        ),
    ];
    for (words, expected, before) in cases {
        let ((text, status), (earlier, earlier_status)) = both(&a64(words), old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        has(&text, expected);
        assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
        has(&earlier, before);
    }
}

/// `mov w0, w2`: the status of the exclusive store is the result.
const MOV_W0_W2: u32 = 0x2a02_03e0;

#[test]
fn an_exclusive_store_names_its_value_and_its_address() {
    let old = profile::before_operand_roles();
    let cases: [(u32, &str, &str); 4] = [
        // stxr w2, x0, [x1]
        (0xc802_7c20, "(value=x0, address=x1)", "(x0=x0, x1=x1)"),
        // stxr w2, x1, [x0]
        (0xc802_7c01, "(value=x1, address=x0)", "(x0=x0, x1=x1)"),
        // stxr w2, xzr, [x1]
        (0xc802_7c3f, "(value=0, address=x1)", "(x1=x1)"),
        // stxr w2, x1, [x1]
        (0xc802_7c21, "(value=x1, address=x1)", "(x1=x1)"),
    ];
    for (word, expected, before) in cases {
        let graph = a64(&[word, MOV_W0_W2, RET]);
        let ((text, status), (earlier, _)) = both(&graph, old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        has(
            &text,
            &format!("__aarch64_store_exclusive_bits64__x2{expected}"),
        );
        has(
            &earlier,
            &format!("__aarch64_store_exclusive_bits64__x2{before}"),
        );
    }
}

/// `cmp x2, x3`.
const CMP_X2_X3: u32 = 0xeb03_005f;

#[test]
fn a_conditional_compare_prints_both_operands_in_order() {
    let old = profile::before_operand_roles();
    let flags = "nzcv=__flags_aarch64_subtract_subtract64(x2, x3))";
    let cases: [(u32, &str, &str, &str); 5] = [
        // ccmp x0, x1, #0xc, eq
        (0xfa41_000c, "bits64", "src1=x0, src2=x1", "x0=x0, x1=x1"),
        // ccmp x1, x0, #0xc, eq
        (0xfa40_002c, "bits64", "src1=x1, src2=x0", "x0=x0, x1=x1"),
        // ccmp x0, #5, #0xc, eq: the immediate is an operand.
        (0xfa45_080c, "bits64", "src1=x0, src2=5", "x0=x0"),
        // ccmp x0, #7, #0xc, eq
        (0xfa47_080c, "bits64", "src1=x0, src2=7", "x0=x0"),
        // ccmp w0, w1, #0xc, eq
        (0x7a41_000c, "bits32", "src1=x0, src2=x1", "x0=x0, x1=x1"),
    ];
    for (word, width, expected, before) in cases {
        let graph = a64(&[CMP_X2_X3, word, CSET_EQ, RET]);
        let name = format!("__aarch64_conditional_compare_{width}_code0_fallback12_subtract__nzcv");
        let ((text, status), (earlier, _)) = both(&graph, old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        has(&text, &format!("{name}({expected}, {flags}"));
        has(&earlier, &format!("{name}({before}, {flags}"));
    }
}

#[test]
fn a_float_conditional_compare_prints_its_operands_in_order() {
    let old = profile::before_operand_roles();
    let flags = "fpcr=fpcr, nzcv=__flags_aarch64_subtract_subtract64(x2, x3))";
    // fccmp d0, d1, #0, eq / fccmp d1, d0, #0, eq
    for (word, expected) in [
        (0x1e61_0400, "src1=v0, src2=v1"),
        (0x1e60_0420, "src1=v1, src2=v0"),
    ] {
        let graph = a64_macho(&[CMP_X2_X3, word, CSET_MI, RET]);
        let ((text, _), (earlier, _)) = both(&graph, old);
        has(
            &text,
            &format!("__aarch64_fccmp_eq_nzcv0_64__nzcv({expected}, {flags}"),
        );
        has(
            &earlier,
            "__aarch64_fccmp_eq_nzcv0_64__nzcv(fpcr=fpcr, v0=v0, v1=v1, nzcv=",
        );
    }
}

/// `st1 {v31.16b, v0.16b}, [x0]`: the vectors wrap from V31 to V0, so
/// their order in memory is not their order by name.
#[test]
fn a_store_of_two_vectors_prints_them_in_memory_order() {
    let graph = a64(&[0x4c00_a01f, RET]);
    let ((text, _), (earlier, _)) = both(&graph, profile::before_operand_roles());
    has(
        &text,
        "__store_memory_lanes_lane_bits8_register_bits128(src1=v31, src2=v0, address=x0);",
    );
    has(
        &earlier,
        "__store_memory_lanes_lane_bits8_register_bits128(v0=v0, v31=v31, x0=x0);",
    );
}

/// `bx lr`.
const BX_LR: [u8; 2] = [0x70, 0x47];

#[test]
fn an_arm32_division_prints_dividend_then_divisor() {
    let old = profile::before_operand_roles();
    let cases: [([u8; 4], &str, &str); 4] = [
        // sdiv r0, r1, r2
        (
            [0x91, 0xfb, 0xf2, 0xf0],
            "return zw_arm_sdiv32(arm_r1, arm_r2);",
            "__aarch64_divide_bits32_signed__arm_r0(arm_r1=arm_r1, arm_r2=arm_r2)",
        ),
        // sdiv r0, r2, r1
        (
            [0x92, 0xfb, 0xf1, 0xf0],
            "return zw_arm_sdiv32(arm_r2, arm_r1);",
            "__aarch64_divide_bits32_signed__arm_r0(arm_r1=arm_r1, arm_r2=arm_r2)",
        ),
        // udiv r0, r1, r2
        (
            [0xb1, 0xfb, 0xf2, 0xf0],
            "return zw_arm_udiv32(arm_r1, arm_r2);",
            "__aarch64_divide_bits32__arm_r0(arm_r1=arm_r1, arm_r2=arm_r2)",
        ),
        // udiv r0, r2, r1
        (
            [0xb2, 0xfb, 0xf1, 0xf0],
            "return zw_arm_udiv32(arm_r2, arm_r1);",
            "__aarch64_divide_bits32__arm_r0(arm_r1=arm_r1, arm_r2=arm_r2)",
        ),
    ];
    for (bytes, expected, before) in cases {
        let graph = thumb(&[&bytes, &BX_LR]);
        let ((text, status), (earlier, earlier_status)) = both(&graph, old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        has(&text, expected);
        assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
        has(&earlier, before);
    }
}

#[test]
fn a_thumb_coprocessor_transfer_is_shown_as_one() {
    let old = profile::before_thumb_coprocessors();
    // mcr p14, 0, r0, c0, c5, 0 (ee00 0e15); bx lr.
    let write = thumb(&[&[0x00, 0xee, 0x15, 0x0e], &BX_LR]);
    let ((text, status), (earlier, earlier_status)) = both(&write, old);
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    has(&text, "__arm_mcr(14, 0, arm_r0, 0, 5, 0);");
    // Before the layer the word was `and lr, r0, r5, lsr #32`: no effect
    // in the text, and complete.
    assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
    assert!(!earlier.contains("__arm_mcr"), "{earlier}");
    assert!(!earlier.contains("arm_r0"), "{earlier}");

    // mrc p15, 0, r0, c13, c0, 3 (ee1d 0f70); bx lr.
    let read = thumb(&[&[0x1d, 0xee, 0x70, 0x0f], &BX_LR]);
    let ((text, status), (earlier, _)) = both(&read, old);
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    has(&text, "__arm_mrc(15, 0, 13, 0, 3)");
    assert!(!earlier.contains("__arm_mrc"), "{earlier}");

    // and.w r0, r1, r2 (ea01 0002) is the same under both.
    let and = thumb(&[&[0x01, 0xea, 0x02, 0x00], &BX_LR]);
    let ((text, status), (earlier, _)) = both(&and, old);
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    has(&text, "return arm_r1 & arm_r2;");
    assert_eq!(text, earlier);
}

/// `movs r7, #1; svc 0; bx lr`: Linux's `exit`, the call number in R7.
#[test]
fn a_supervisor_call_shows_the_number_and_argument_registers() {
    let graph = thumb(&[&[0x01, 0x27], &[0x00, 0xdf], &BX_LR]);
    let ((text, status), (earlier, earlier_status)) = both(&graph, profile::before_svc_registers());
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    // The write of R7 is an input of the call, with R0 to R6 and R12.
    has(&text, "__svc_0x0__arm_r0(");
    has(&text, "arm_r7=1");
    for register in [
        "arm_r0=", "arm_r1=", "arm_r2=", "arm_r3=", "arm_r4=", "arm_r5=", "arm_r6=", "arm_r12=",
    ] {
        has(&text, register);
    }
    // Before the layer the call read R0 to R3 only, and the number was
    // not in the text.
    assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
    has(&earlier, "__svc_0x0__arm_r0(");
    assert!(!earlier.contains("arm_r7"), "{earlier}");
    assert!(!earlier.contains("arm_r12"), "{earlier}");
}

/// `ret x1` and `ret` after X30 was given another value branch to that
/// value: the caller's code after the call does not run next.
#[test]
fn an_aarch64_return_through_another_value_is_an_indirect_jump() {
    let old = profile::before_return_targets();
    let cases: [(&[u32], &str); 7] = [
        // mov x30, x1; ret
        (&[0xaa01_03fe, RET], "__jump_indirect(x1);"),
        // mov x0, #0; ret x1
        (&[0xd280_0000, 0xd65f_0020], "__jump_indirect(x1);"),
        // stp x29, x1, [sp, #-16]!; ldp x29, x30, [sp], #16; ret
        (&[0xa9bf_07fd, 0xa8c1_7bfd, RET], "__jump_indirect(x1);"),
        // ldr x30, [x0]; ret
        (&[0xf940_001e, RET], "__jump_indirect(*(uint64_t*)x0);"),
        // add x30, x1, x2; ret
        (&[0x8b02_003e, RET], "__jump_indirect(x1 + x2);"),
        // add x30, x30, #4; ret
        (&[0x9100_13de, RET], "__jump_indirect(x30 + 4);"),
        // adr x30, .+8; ret
        (&[0x1000_005e, RET], "__jump_indirect(0x140001008);"),
    ];
    for (words, expected) in cases {
        let ((text, status), (earlier, earlier_status)) = both(&a64(words), old);
        assert_eq!(status, DecompilationStatus::Partial, "{text}");
        has(&text, expected);
        // Before the layer: a return, complete.
        assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
        assert!(!earlier.contains("__jump_indirect"), "{earlier}");
    }
    // `mov x19, #0; br x1` prints the same way under both.
    let ((text, status), (earlier, _)) = both(&a64(&[0xd280_0013, 0xd61f_0020]), old);
    assert_eq!(status, DecompilationStatus::Partial, "{text}");
    has(&text, "__jump_indirect(x1);");
    assert_eq!(text, earlier);
    // `mov x0, #0; br x1`, with the link register and every preserved
    // register as at entry: an indirect jump up to the profile before bit
    // 101, and under it a tail call (the function names no memory,
    // `tail_register_tests`). `mov x0, #0; ret x1` above stays the jump.
    let mixed = profile::before_mixed_tail_jumps();
    let ((br, br_status), (br_earlier, br_earlier_status)) =
        both(&a64(&[0xd280_0000, 0xd61f_0020]), mixed);
    assert_eq!(br_earlier_status, DecompilationStatus::Partial);
    has(&br_earlier, "__jump_indirect(x1);");
    assert_eq!(br_status, DecompilationStatus::Complete, "{br}");
    has(
        &br,
        "return (((uint64_t (*)())x1)(0) /* arguments inferred */); /* tail call */",
    );
}

#[test]
fn an_aarch64_return_through_the_callers_link_stays_a_return() {
    let old = profile::before_return_targets();
    let cases: [&[u32]; 6] = [
        // mov x0, #0; ret
        &[0xd280_0000, RET],
        // stp x29, x30, [sp, #-16]!; mov x29, sp; bl; ldp x29, x30, [sp], #16; ret
        &[0xa9bf_7bfd, 0x9100_03fd, 0x9400_0010, 0xa8c1_7bfd, RET],
        // stp x29, x30, [sp, #-16]!; ldp x29, x30, [sp], #16; ret
        &[0xa9bf_7bfd, 0xa8c1_7bfd, RET],
        // ldp x29, x30, [sp], #16; ret: the store is outside the fragment.
        &[0xa8c1_7bfd, RET],
        // paciasp; stp x29, x30, [sp, #-16]!; ldp x29, x30, [sp], #16; retaa
        &[0xd503_233f, 0xa9bf_7bfd, 0xa8c1_7bfd, 0xd65f_0bff],
        // paciasp; stp; ldp; autiasp; ret
        &[0xd503_233f, 0xa9bf_7bfd, 0xa8c1_7bfd, 0xd503_23bf, RET],
    ];
    for words in cases {
        let ((text, status), (earlier, _)) = both(&a64(words), old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        assert!(!text.contains("__jump_indirect"), "{text}");
        assert_eq!(text, earlier);
    }
}

#[test]
fn an_arm32_return_through_another_value_is_an_indirect_jump() {
    let old = profile::before_return_targets();
    let flagged: [&[&[u8]]; 2] = [
        // mov lr, r1; bx lr
        &[&[0x8e, 0x46], &BX_LR],
        // push {r1}; pop {pc}
        &[&[0x02, 0xb4], &[0x00, 0xbd]],
    ];
    for bytes in flagged {
        let ((text, status), (earlier, earlier_status)) = both(&thumb(bytes), old);
        assert_eq!(status, DecompilationStatus::Partial, "{text}");
        has(&text, "__jump_indirect(arm_r1);");
        assert_eq!(earlier_status, DecompilationStatus::Complete, "{earlier}");
        assert!(!earlier.contains("__jump_indirect"), "{earlier}");
    }
    let kept: [&[&[u8]]; 3] = [
        // bx lr
        &[&BX_LR],
        // push {r4, lr}; pop {r4, pc}
        &[&[0x10, 0xb5], &[0x10, 0xbd]],
        // pop {pc}: the push is outside the fragment.
        &[&[0x00, 0xbd]],
    ];
    for bytes in kept {
        let ((text, status), (earlier, _)) = both(&thumb(bytes), old);
        assert_eq!(status, DecompilationStatus::Complete, "{text}");
        assert!(!text.contains("__jump_indirect"), "{text}");
        assert_eq!(text, earlier);
    }
}
