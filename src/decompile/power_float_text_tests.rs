//! PowerPC floating-point values print as C expressions where every value
//! around them is floating point, and as calls on bits elsewhere.
//! Instructions are lifted from their bytes.

use crate::decompile::calls::CalleeSource;
use crate::decompile::pipeline::{GraphSideInfo, build_options, native};
use crate::decompile::profile;
use crate::decompile::system_float_values_tests::graph;
use crate::ir::lift_function_for_profile;

struct NoCallees;

impl CalleeSource for NoCallees {}

const BLR: &[u8] = &[0x4e, 0x80, 0x00, 0x20];
// lfs f7, 0(r3); lfs f8, 4(r3)
const LFS_F7: &[u8] = &[0xc0, 0xe3, 0x00, 0x00];
const LFS_F8: &[u8] = &[0xc1, 0x03, 0x00, 0x04];
// fadds f3, f7, f8; fmadds f6, f7, f8, f3
const FADDS_F3: &[u8] = &[0xec, 0x67, 0x40, 0x2a];
const FMADDS_F6: &[u8] = &[0xec, 0xc7, 0x1a, 0x3a];
// stfs f6, 12(r3); stfd f6, 16(r3)
const STFS_F6: &[u8] = &[0xd0, 0xc3, 0x00, 0x0c];
const STFD_F6: &[u8] = &[0xd8, 0xc3, 0x00, 0x10];

fn text(code: &[&[u8]]) -> String {
    let mut graph = graph("elf", "cell_ppu", 0x10000, &[(code, &[])]);
    for insn in &mut graph.blocks[0].instructions {
        if insn.bytes.as_slice() == BLR {
            insn.flow = "return".into();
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
fn arithmetic_on_floats_loaded_and_stored_as_floats_is_infix() {
    let text = text(&[LFS_F7, LFS_F8, FADDS_F3, FMADDS_F6, STFS_F6, BLR]);
    assert!(text.contains("float v1 = *(float*)ppc_r3;"), "{text}");
    assert!(text.contains("*(float*)(ppc_r3 + 0xc) = "), "{text}");
    assert!(text.contains(" * ") && text.contains(" + "), "{text}");
    assert!(!text.contains("__ppc_"), "{text}");
}

#[test]
fn a_float_that_is_stored_as_integer_bits_keeps_the_call_style() {
    // stfd stores the FPR's bits as a word of memory: the value stays an
    // operation on bits.
    let text = text(&[LFS_F7, LFS_F8, FADDS_F3, FMADDS_F6, STFD_F6, BLR]);
    assert!(text.contains("__ppc_"), "{text}");
    assert!(!text.contains("float v"), "{text}");
}

#[test]
fn a_constant_stored_through_the_big_endian_swap_prints_as_the_constant() {
    // li r4, 0; stw r4, 0(r3); stw r4, 4(r3); li r5, 1; stw r5, 8(r3); blr
    let li_r4_0: &[u8] = &[0x38, 0x80, 0x00, 0x00];
    let stw_r4_0: &[u8] = &[0x90, 0x83, 0x00, 0x00];
    let stw_r4_4: &[u8] = &[0x90, 0x83, 0x00, 0x04];
    let li_r5_1: &[u8] = &[0x38, 0xa0, 0x00, 0x01];
    let stw_r5_8: &[u8] = &[0x90, 0xa3, 0x00, 0x08];
    let text = text(&[li_r4_0, stw_r4_0, stw_r4_4, li_r5_1, stw_r5_8, BLR]);
    assert!(!text.contains("__byte_swap"), "{text}");
}
