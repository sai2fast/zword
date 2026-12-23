//! Bounded effects for the 32-bit x86 instructions the lifter does not
//! model, on Delphi images only.
//!
//! The i386 lifter gives such an instruction (x87 arithmetic, `idiv`, a
//! `rep` copy) a plain opaque effect, which makes every register and all
//! memory unknown after it. The decoder says exactly what the instruction
//! may write, so the effect is limited to that, as the x86-64 core schema
//! does (`crate::ir::i386_bounded_opaque`). The instruction itself stays
//! opaque in the text. One that moves the stack pointer stays unbounded.

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Formatter, Instruction, InstructionInfoFactory,
    MasmFormatter, OpAccess, Register,
};

use crate::ir::{DividendHigh, Effect, FunctionIr, LiftStatus};

/// The reasons the i386 lifter gives for an instruction it does not model
/// (`x86_32_ir`). Any other opaque effect is left alone.
const REASONS: [&str; 2] = [
    "instruction or operand form is not modeled for 32-bit x86",
    "atomic or repeat prefix semantics are not modeled",
];

/// Bound every unmodeled instruction of a Delphi function, and model its
/// 32-bit multiplies, divides and string instructions. Returns how many
/// effects changed; the lift counts follow only the exact ones.
pub(super) fn bound_unmodeled(ir: &mut FunctionIr) -> usize {
    if ir.delphi.is_none() {
        return 0;
    }
    let (mut bounded, mut exact) = (0, 0);
    let mut factory = InstructionInfoFactory::new();
    for block in &mut ir.blocks {
        // What the block has made EDX hold, for the divide it prepares.
        let mut high = None;
        for instruction in &mut block.instructions {
            let decoded = crate::ir::decode_hex(instruction.bytes.as_str()).map(|bytes| {
                let decoded =
                    Decoder::with_ip(32, &bytes, instruction.address, DecoderOptions::NONE)
                        .decode();
                (bytes, decoded)
            });
            let Some((bytes, decoded)) = decoded else {
                high = None;
                continue;
            };
            let before = high;
            high = dividend_high(&mut factory, &decoded, before);
            let [Effect::Opaque { reason }] = instruction.effects.as_slice() else {
                continue;
            };
            if instruction.status != LiftStatus::Opaque || !REASONS.contains(&reason.as_str()) {
                continue;
            }
            // A bare `wait` only delivers a fault that is already pending.
            if bytes == [0x9b] {
                instruction.effects = vec![Effect::Nop];
                instruction.status = LiftStatus::Exact;
                exact += 1;
                bounded += 1;
                continue;
            }
            if let Some(effects) = crate::ir::i386_moves(&decoded) {
                instruction.effects = effects;
                instruction.status = LiftStatus::Exact;
                exact += 1;
                bounded += 1;
                continue;
            }
            // The text says which instruction it could not express.
            let mut text = String::new();
            MasmFormatter::new().format(&decoded, &mut text);
            if let Some(effects) = crate::ir::i386_wide_arithmetic(&decoded, before) {
                instruction.effects = effects;
                instruction.status = LiftStatus::Partial;
                bounded += 1;
            } else if let Some(mut effect) =
                crate::ir::i386_bounded_opaque(&bytes, instruction.address, &text)
            {
                // A string compare or scan reads memory only.
                if let Effect::BoundedOpaque { memory, .. } = &mut effect {
                    *memory &=
                        factory.info(&decoded).used_memory().iter().any(|used| {
                            !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
                        });
                }
                instruction.effects = if is_fpu(&bytes) {
                    crate::ir::i386_fpu_effects(&decoded, effect)
                } else {
                    vec![effect]
                };
                bounded += 1;
            }
        }
    }
    ir.exact_count += exact;
    ir.opaque_count = ir.opaque_count.saturating_sub(exact);
    bounded
}

/// Whether the bytes are an x87 instruction, `fwait` before it included.
fn is_fpu(bytes: &[u8]) -> bool {
    matches!(bytes, [0xd8..=0xdf, ..] | [0x9b, 0xd8..=0xdf, ..])
}

/// What EDX holds after an instruction: `cdq` and `xor edx, edx` set it, any
/// other write of it (or of EAX, for the sign) ends that.
fn dividend_high(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    before: Option<DividendHigh>,
) -> Option<DividendHigh> {
    match instruction.code() {
        Code::Cdq => return Some(DividendHigh::Sign),
        Code::Xor_r32_rm32 | Code::Xor_rm32_r32
            if instruction.op0_register() == Register::EDX
                && instruction.op1_register() == Register::EDX =>
        {
            return Some(DividendHigh::Zero);
        }
        _ => {}
    }
    if instruction.is_invalid() || instruction.flow_control() != FlowControl::Next {
        return None;
    }
    let ended = factory
        .info(instruction)
        .used_registers()
        .iter()
        .filter(|used| !matches!(used.access(), OpAccess::Read | OpAccess::CondRead))
        .any(|used| match used.register().full_register32() {
            Register::EDX => true,
            Register::EAX => before == Some(DividendHigh::Sign),
            _ => false,
        });
    before.filter(|_| !ended)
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
    fn sample(delphi: Option<u8>) -> FunctionIr {
        FunctionIr {
            delphi,
            x87: None,
            x87_numbers: Vec::new(),
            float_args: 0,
            result_read: false,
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
        let mut ir = sample(Some(0));
        assert_eq!(bound_unmodeled(&mut ir), 1);
        let instructions = &ir.blocks[0].instructions;
        assert!(matches!(
            instructions[0].effects.as_slice(),
            [Effect::BoundedOpaque { registers, flags: true, memory: false, .. }]
                if registers == &["eax".to_string(), "edx".to_string()]
        ));
        assert_eq!(
            instructions[1].effects,
            sample(Some(0)).blocks[0].instructions[1].effects
        );
        assert_eq!(
            instructions[2].effects,
            sample(Some(0)).blocks[0].instructions[2].effects
        );
        assert_eq!(instructions[0].status, LiftStatus::Opaque);
        assert_eq!(ir.opaque_count, 3);
    }

    #[test]
    fn non_delphi_images_are_left_alone() {
        let mut ir = sample(None);
        assert_eq!(bound_unmodeled(&mut ir), 0);
        assert_eq!(
            format!("{:?}", ir.blocks),
            format!("{:?}", sample(None).blocks)
        );
    }

    /// A Delphi function of opaque instructions with the given addresses
    /// and hex bytes, each for `reason`.
    fn run_of(codes: &[(u64, &str)], reason: &str) -> FunctionIr {
        let mut ir = sample(Some(0));
        ir.blocks[0].instructions = codes
            .iter()
            .map(|(address, bytes)| instruction(*address, bytes, LiftStatus::Opaque, reason))
            .collect();
        ir
    }

    fn write_count(effects: &[Effect]) -> usize {
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Write { .. }))
            .count()
    }

    #[test]
    fn repeated_string_instructions_are_modeled_as_what_they_do() {
        // repe cmpsb; rep movsd.
        let mut ir = run_of(&[(0x1000, "f3a6"), (0x1002, "f3a5")], REASONS[1]);
        assert_eq!(bound_unmodeled(&mut ir), 2);
        for instruction in &ir.blocks[0].instructions {
            assert!(
                instruction
                    .effects
                    .iter()
                    .any(|effect| matches!(effect, Effect::X86String { i386: true, .. })),
                "{:?}",
                instruction.effects
            );
        }
    }

    #[test]
    fn a_divide_is_modeled_only_while_edx_still_holds_its_high_half() {
        // cdq; idiv ecx: the sign of EAX is the high half.
        let mut ir = run_of(&[(0x1000, "99"), (0x1001, "f7f9")], REASONS[0]);
        bound_unmodeled(&mut ir);
        assert_eq!(write_count(&ir.blocks[0].instructions[1].effects), 2);
        // idiv ecx alone: the high half is unknown, so only the bound applies.
        let mut ir = run_of(&[(0x1000, "f7f9")], REASONS[0]);
        bound_unmodeled(&mut ir);
        assert!(matches!(
            ir.blocks[0].instructions[0].effects.as_slice(),
            [Effect::BoundedOpaque { memory: false, .. }]
        ));
        // xor edx, edx; div ecx: a zero high half is modeled too.
        let mut ir = run_of(&[(0x1000, "31d2"), (0x1002, "f7f1")], REASONS[0]);
        bound_unmodeled(&mut ir);
        assert_eq!(write_count(&ir.blocks[0].instructions[1].effects), 2);
        // cdq; mov eax, 1; idiv ecx: the move ends the sign, so no write is modeled.
        let mut ir = run_of(
            &[(0x1000, "99"), (0x1001, "b801000000"), (0x1006, "f7f9")],
            REASONS[0],
        );
        bound_unmodeled(&mut ir);
        assert_eq!(write_count(&ir.blocks[0].instructions[2].effects), 0);
    }

    #[test]
    fn a_bare_wait_is_exact_and_changes_nothing() {
        let mut ir = run_of(&[(0x1000, "9b")], REASONS[0]);
        assert_eq!(bound_unmodeled(&mut ir), 1);
        let wait = &ir.blocks[0].instructions[0];
        assert_eq!(wait.status, LiftStatus::Exact);
        assert!(matches!(wait.effects.as_slice(), [Effect::Nop]));
        // Outside Delphi the wait keeps its opaque effect.
        let mut plain = sample(None);
        plain.blocks[0].instructions = run_of(&[(0x1000, "9b")], REASONS[0]).blocks[0]
            .instructions
            .clone();
        assert_eq!(bound_unmodeled(&mut plain), 0);
        assert_eq!(plain.blocks[0].instructions[0].status, LiftStatus::Opaque);
    }
}
