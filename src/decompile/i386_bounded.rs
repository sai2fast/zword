//! Bounded effects for the 32-bit x86 instructions the lifter does not
//! model, on Delphi images only.
//!
//! The i386 lifter gives such an instruction (x87 arithmetic, `idiv`, a
//! `rep` copy) a plain opaque effect, which makes every register and all
//! memory unknown after it. The decoder says exactly what the instruction
//! may write, so the effect is limited to that, as the x86-64 core schema
//! does (`crate::ir::i386_bounded_opaque`). The instruction itself stays
//! opaque in the text. One that moves the stack pointer stays unbounded.

use crate::ir::{Effect, FunctionIr, LiftStatus};

/// The reasons the i386 lifter gives for an instruction it does not model
/// (`x86_32_ir`). Any other opaque effect is left alone.
const REASONS: [&str; 2] = [
    "instruction or operand form is not modeled for 32-bit x86",
    "atomic or repeat prefix semantics are not modeled",
];

/// Bound every unmodeled instruction of a Delphi function. Returns how
/// many effects changed; the lift counts stay as they are.
pub(super) fn bound_unmodeled(ir: &mut FunctionIr) -> usize {
    if !ir.delphi {
        return 0;
    }
    let mut bounded = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let [Effect::Opaque { reason }] = instruction.effects.as_slice() else {
            continue;
        };
        if instruction.status != LiftStatus::Opaque || !REASONS.contains(&reason.as_str()) {
            continue;
        }
        let Some(bytes) = crate::ir::decode_hex(instruction.bytes.as_str()) else {
            continue;
        };
        if let Some(effect) =
            crate::ir::i386_bounded_opaque(&bytes, instruction.address, reason.as_str())
        {
            instruction.effects = vec![effect];
            bounded += 1;
        }
    }
    bounded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::ir::{InstructionIr, IrBlock};

    fn instruction(address: u64, bytes: &str, status: LiftStatus, reason: &str) -> InstructionIr {
        InstructionIr {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: bytes.into(),
            status,
            effects: vec![Effect::Opaque {
                reason: reason.into(),
            }],
            pe_import: None,
        }
    }

    /// Three opaque instructions: `idiv ecx` and `enter` with the two listed
    /// reasons, and one with another reason that must stay as it is.
    fn sample(delphi: bool) -> FunctionIr {
        FunctionIr {
            delphi,
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: 0x1000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions: vec![
                    instruction(0x1000, "f7f9", LiftStatus::Opaque, REASONS[0]),
                    instruction(0x1002, "c8100000", LiftStatus::Opaque, REASONS[1]),
                    instruction(0x1006, "d9ee", LiftStatus::Opaque, "some other reason"),
                ],
            }],
            exact_count: 0,
            partial_count: 0,
            opaque_count: 3,
            lift_coverage: Vec::new(),
        }
    }

    #[test]
    fn delphi_bounds_only_the_two_listed_reasons() {
        let mut ir = sample(true);
        assert_eq!(bound_unmodeled(&mut ir), 1);
        let instructions = &ir.blocks[0].instructions;
        assert!(matches!(
            instructions[0].effects.as_slice(),
            [Effect::BoundedOpaque { registers, flags: true, memory: false, .. }]
                if registers == &["eax".to_string(), "edx".to_string()]
        ));
        assert_eq!(
            instructions[1].effects,
            sample(true).blocks[0].instructions[1].effects
        );
        assert_eq!(
            instructions[2].effects,
            sample(true).blocks[0].instructions[2].effects
        );
        assert_eq!(instructions[0].status, LiftStatus::Opaque);
        assert_eq!(ir.opaque_count, 3);
    }

    #[test]
    fn non_delphi_images_are_left_alone() {
        let mut ir = sample(false);
        assert_eq!(bound_unmodeled(&mut ir), 0);
        assert_eq!(
            format!("{:?}", ir.blocks),
            format!("{:?}", sample(false).blocks)
        );
    }
}
