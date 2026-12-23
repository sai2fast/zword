//! PowerPC floating-point results: a function that leaves its result in F1
//! returns it, one that only computes in F1 returns R3. Instructions are
//! lifted from their bytes.

use crate::decompile::calls::CalleeSource;
use crate::decompile::pipeline::{GraphSideInfo, build_options, native};
use crate::decompile::profile;
use crate::decompile::system_float_values_tests::graph;
use crate::ir::lift_function_for_profile;

struct NoCallees;

impl CalleeSource for NoCallees {}

const BLR: &[u8] = &[0x4e, 0x80, 0x00, 0x20];
const LIS_R3_1: &[u8] = &[0x3c, 0x60, 0x00, 0x01];
const ADDI_R3_0X100: &[u8] = &[0x38, 0x63, 0x01, 0x00];
const LFS_F1_R3: &[u8] = &[0xc0, 0x23, 0x00, 0x00];
const MR_R9_R4: &[u8] = &[0x7c, 0x89, 0x23, 0x78];
const MR_R5_R9: &[u8] = &[0x7d, 0x25, 0x4b, 0x78];
const BL: &[u8] = &[0x48, 0x00, 0x01, 0x01];
const LI_R3_1: &[u8] = &[0x38, 0x60, 0x00, 0x01];
// fcmpu cr0, f1, f1
const FCMPU_F1: &[u8] = &[0xfc, 0x01, 0x08, 0x00];

fn text(code: &[&[u8]]) -> String {
    let mut graph = graph("elf", "cell_ppu", 0x10000, &[(code, &[])]);
    for insn in &mut graph.blocks[0].instructions {
        if insn.bytes.as_slice() == BLR {
            insn.flow = "return".into();
        } else if insn.bytes.as_slice() == BL {
            insn.flow = "call".into();
            insn.successors = vec![insn.address + u64::from(insn.size)].into();
        } else {
            insn.successors = vec![insn.address + u64::from(insn.size)].into();
        }
    }
    let profile = profile::for_graph(profile::current(), &graph);
    let ir = lift_function_for_profile(&graph, profile);
    let side = GraphSideInfo::for_semantics(&graph, profile, &NoCallees);
    native(ir, side, profile, &build_options(profile), &NoCallees)
        .decompilation
        .text()
}

#[test]
fn a_value_loaded_into_f1_is_the_result_not_the_address_in_r3() {
    // lis r3,1; addi r3,r3,0x100; lfs f1,0(r3); blr
    let text = text(&[LIS_R3_1, ADDI_R3_0X100, LFS_F1_R3, BLR]);
    // The result is the float read from the address, not the address.
    assert!(text.contains("return *(float*)0x10100;"), "{text}");
    assert!(text.contains("double sub_10000("), "{text}");
    assert!(!text.contains("return 0x10100"), "{text}");
}

#[test]
fn an_integer_result_stays_when_f1_is_only_scratch() {
    // lis r3,1; addi r3,r3,0x100; lfs f1,0(r3); fcmpu cr0,f1,f1; li r3,1; blr
    let text = text(&[LIS_R3_1, ADDI_R3_0X100, LFS_F1_R3, FCMPU_F1, LI_R3_1, BLR]);
    assert!(text.contains("return 1;"), "{text}");
}

#[test]
fn a_scratch_copy_in_r9_does_not_make_a_seven_argument_call() {
    // mr r9,r4; mr r5,r9; bl +0x100; blr
    let text = text(&[MR_R9_R4, MR_R5_R9, BL, BLR]);
    assert!(text.contains("sub_10108("), "{text}");
    assert!(
        !text.contains("ppc_r7") && !text.contains("ppc_r8"),
        "{text}"
    );
}

#[test]
fn a_callee_saved_vector_register_save_is_not_shown() {
    // li r0,-240; stvx v27,r1,r0; li r3,1; blr
    const LI_R0: &[u8] = &[0x38, 0x00, 0xff, 0x10];
    const STVX_V27: &[u8] = &[0x7f, 0x61, 0x01, 0xce];
    let text = text(&[LI_R0, STVX_V27, LI_R3_1, BLR]);
    assert!(text.contains("saves of ppc_v27 not shown"), "{text}");
    assert!(!text.contains("uint128_t"), "{text}");
}

#[test]
fn what_a_call_left_in_f1_is_not_a_float_return() {
    // lfs f1,0(r3); bl +0x100; blr
    let text = text(&[LFS_F1_R3, BL, BLR]);
    assert!(!text.contains("__result_ppc_f1"), "{text}");
    assert!(!text.contains("/*double*/"), "{text}");
}
