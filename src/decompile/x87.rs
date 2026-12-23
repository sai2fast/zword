//! The x87 register-clearing sequence (the valid-C layer, `PassSet::VALID_C`).
//!
//! A compiler that clears the registers a function used before it returns
//! (GCC's `-fzero-call-used-regs=all`) also clears the x87 register stack:
//! it pushes `N` zeros (`fldz`, `d9 ee`) and pops them again (`fstp st(0)`,
//! `dd d8`), eight of each at every return. The lifter does not model the
//! x87 stack, so each of those instructions is an opaque effect, and an
//! opaque effect makes everything after it unknown.
//!
//! The pushes and pops of one such run leave the x87 stack as deep as it
//! was. Nothing the lifter tracks is an x87 register, the x87 status word
//! or its tag word, so the run changes no tracked state and reads none: it
//! is modeled as a run of no-operations. Only a run inside one block, with
//! the pops directly after the pushes, is modeled, and only as many pairs
//! as there are pushes and pops; any other x87 instruction (a load, a
//! store, long double arithmetic) stays the opaque effect it was.

use crate::ir::{Effect, FunctionIr, LiftStatus};

/// `fldz`: push +0.0 onto the x87 stack.
const FLDZ: &str = "d9ee";
/// `fstp st(0)`: pop the top of the x87 stack, storing it nowhere.
const FSTP_ST0: &str = "ddd8";

/// Whether the graph's instructions are x86 code, whose bytes the
/// sequence is matched against.
pub(super) fn is_x86(architecture: &str) -> bool {
    matches!(architecture, "x86_64" | "x86" | "i386")
}

/// The lift of an x87 instruction: an opaque effect, or from the x86-64
/// core schema one bounded to what the instruction may write, which for
/// these two is no tracked register, segment base, flag or memory.
fn is_opaque(status: LiftStatus, effects: &[Effect]) -> bool {
    status == LiftStatus::Opaque
        && match effects {
            [Effect::Opaque { .. }] => true,
            [
                Effect::BoundedOpaque {
                    registers,
                    segment_bases,
                    flags,
                    direction_flag,
                    memory,
                    ..
                },
            ] => {
                registers.is_empty()
                    && segment_bases.is_empty()
                    && !flags
                    && !direction_flag
                    && !memory
            }
            _ => false,
        }
}

/// Model every balanced run of `fldz` pushes directly followed by `fstp
/// st(0)` pops as no-operations. Returns the number of instructions
/// modeled; the function's lift counts follow.
pub(super) fn model_clearing(ir: &mut FunctionIr) -> usize {
    let mut modeled = 0;
    for block in &mut ir.blocks {
        let instructions = &mut block.instructions;
        let mut index = 0;
        while index < instructions.len() {
            let is = |at: usize, bytes: &str| {
                instructions.get(at).is_some_and(|insn| {
                    insn.bytes.as_str() == bytes && is_opaque(insn.status, &insn.effects)
                })
            };
            if !is(index, FLDZ) {
                index += 1;
                continue;
            }
            let pushes_start = index;
            while is(index, FLDZ) {
                index += 1;
            }
            let pops_start = index;
            while is(index, FSTP_ST0) {
                index += 1;
            }
            let pairs = (pops_start - pushes_start).min(index - pops_start);
            // The innermost pairs: the last pushes and the first pops.
            for at in (pops_start - pairs..pops_start).chain(pops_start..pops_start + pairs) {
                let insn = &mut instructions[at];
                insn.status = LiftStatus::Exact;
                insn.effects = vec![Effect::Nop];
            }
            modeled += 2 * pairs;
            // Pops past the pairs are left as they were.
            index = pops_start + pairs;
        }
    }
    if modeled > 0 {
        ir.opaque_count = ir.opaque_count.saturating_sub(modeled);
        ir.exact_count += modeled;
    }
    modeled
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{InstructionIr, IrBlock};

    fn insn(address: u64, bytes: &str) -> InstructionIr {
        let (status, effects) = if bytes == "c3" {
            (
                LiftStatus::Exact,
                vec![Effect::Return { stack_pop_bytes: 0 }],
            )
        } else {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: "instruction semantics are not implemented".to_owned(),
                }],
            )
        };
        InstructionIr {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: bytes.into(),
            status,
            effects,
            pe_import: None,
        }
    }

    fn function(bytes: &[&str]) -> FunctionIr {
        let instructions: Vec<InstructionIr> = bytes
            .iter()
            .enumerate()
            .map(|(index, bytes)| insn(0x1000 + 2 * index as u64, bytes))
            .collect();
        let opaque_count = instructions
            .iter()
            .filter(|insn| insn.status == LiftStatus::Opaque)
            .count();
        FunctionIr {
            delphi: None,
            x87: None,
            x87_numbers: Vec::new(),
            float_args: 0,
            result_read: false,
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 0,
            entry: 0x1000,
            status: crate::analysis::AnalysisStatus::Complete,
            boundary_confidence: crate::analysis::BoundaryConfidence::Unknown,
            exact_count: instructions.len() - opaque_count,
            partial_count: 0,
            opaque_count,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions,
            }],
            lift_coverage: Vec::new(),
        }
    }

    fn opaque(ir: &FunctionIr) -> Vec<bool> {
        ir.blocks[0]
            .instructions
            .iter()
            .map(|insn| insn.status == LiftStatus::Opaque)
            .collect()
    }

    #[test]
    fn eight_pushes_and_eight_pops_are_no_operations() {
        let mut bytes = vec![FLDZ; 8];
        bytes.extend([FSTP_ST0; 8]);
        bytes.push("c3");
        let mut ir = function(&bytes);
        assert_eq!(model_clearing(&mut ir), 16);
        assert!(opaque(&ir).iter().all(|opaque| !opaque));
        assert_eq!((ir.exact_count, ir.opaque_count), (17, 0));
        assert!(
            ir.blocks[0].instructions[..16]
                .iter()
                .all(|insn| insn.effects == [Effect::Nop])
        );
    }

    #[test]
    fn the_core_schema_bounded_lift_is_matched() {
        let mut ir = function(&[FLDZ, FSTP_ST0, "c3"]);
        for insn in &mut ir.blocks[0].instructions[..2] {
            insn.effects = vec![Effect::BoundedOpaque {
                reason: "instruction semantics are not implemented".to_owned(),
                registers: Vec::new(),
                segment_bases: Vec::new(),
                flags: false,
                direction_flag: false,
                memory: false,
            }];
        }
        assert_eq!(model_clearing(&mut ir), 2);
        // One that may write a tracked register is not.
        let mut ir = function(&[FLDZ, FSTP_ST0, "c3"]);
        ir.blocks[0].instructions[1].effects = vec![Effect::BoundedOpaque {
            reason: String::new(),
            registers: vec!["rax".to_owned()],
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory: false,
        }];
        assert_eq!(model_clearing(&mut ir), 0);
    }

    #[test]
    fn only_balanced_pairs_are_modeled() {
        // An extra push before the run and an extra pop after it stay
        // opaque: each changes the depth of the x87 stack.
        let mut ir = function(&[FLDZ, FLDZ, FLDZ, FSTP_ST0, FSTP_ST0, "c3"]);
        assert_eq!(model_clearing(&mut ir), 4);
        assert_eq!(opaque(&ir), [true, false, false, false, false, false]);
        let mut ir = function(&[FLDZ, FSTP_ST0, FSTP_ST0, "c3"]);
        assert_eq!(model_clearing(&mut ir), 2);
        assert_eq!(opaque(&ir), [false, false, true, false]);
        // A pop with no push before it, or a push whose pop is not next,
        // is no clearing run.
        let mut ir = function(&[FSTP_ST0, "d9e8", FSTP_ST0, FLDZ, "c3"]);
        assert_eq!(model_clearing(&mut ir), 0);
        assert_eq!(opaque(&ir), [true, true, true, true, false]);
    }
}
