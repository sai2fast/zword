//! Bounded effects for the 32-bit x86 instructions the lifter does not
//! model, on Delphi images only.
//!
//! The i386 lifter gives such an instruction (x87 arithmetic, `idiv`, a
//! `rep` copy) a plain opaque effect, which makes every register and all
//! memory unknown after it. The decoder says exactly what the instruction
//! may write, so the effect is limited to that, as the x86-64 core schema
//! does (`crate::ir::i386_bounded_opaque`). The instruction itself stays
//! opaque in the text. One that moves the stack pointer stays unbounded.

use std::collections::{HashMap, HashSet};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Formatter, Instruction, InstructionInfoFactory,
    MasmFormatter, OpAccess, Register, RflagsBits,
};

use crate::ir::{BinaryOp, DividendHigh, Effect, FunctionIr, LiftStatus, Location, Value};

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
    let mut bounded = fold_halving(ir);
    let mut exact = 0;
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
            let exact_effects = crate::ir::i386_moves(&decoded)
                .or_else(|| crate::ir::i386_bit_test(&decoded))
                .or_else(|| crate::ir::i386_locked_counter(&decoded));
            if let Some(effects) = exact_effects {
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

/// The six flags `adc` leaves.
const SIX_FLAGS: u32 = RflagsBits::OF
    | RflagsBits::SF
    | RflagsBits::ZF
    | RflagsBits::AF
    | RflagsBits::CF
    | RflagsBits::PF;

/// Most blocks followed when looking for a read of the flags.
const MAX_FLAG_BLOCKS: usize = 64;

/// Fold Delphi's signed halving, `sar r, 1; jns +3; adc r, 0`, into the
/// quotient the `sar` writes. The `adc` adds back the bit the shift lost
/// when the result is negative, so the pair leaves `x / 2`, rounded toward
/// zero. The `sar` keeps its flags on the old value, so the `jns` still
/// tests the sign of `x >> 1`, and the `adc` becomes a nop. The place is
/// changed only when the second block has no other predecessor and no path
/// from the `adc` reads the flags it leaves before they are all written.
/// Returns how many places changed.
fn fold_halving(ir: &mut FunctionIr) -> usize {
    let index: HashMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let mut preds: HashMap<u64, Vec<u64>> = HashMap::new();
    for block in &ir.blocks {
        for &next in &block.successors {
            preds.entry(next).or_default().push(block.start);
        }
    }
    // Each place: the block holding the `sar` and `jns`, the block of the
    // `adc`, and the value the `sar` now writes.
    let mut places = Vec::new();
    for (position, first) in ir.blocks.iter().enumerate() {
        let [.., sar, jns] = first.instructions.as_slice() else {
            continue;
        };
        let Some(register) =
            (0u8..8).find(|&r| sar.bytes.as_str() == format!("d1{:02x}", 0xf8 | r))
        else {
            continue;
        };
        if jns.bytes.as_str() != "7903"
            || jns.address != sar.address.wrapping_add(2)
            || sar.status != LiftStatus::Exact
            || jns.status != LiftStatus::Exact
        {
            continue;
        }
        let adc_at = jns.address + 2;
        let target = adc_at + 3;
        let Some(&second) = index.get(&adc_at) else {
            continue;
        };
        let second_block = &ir.blocks[second];
        let [adc] = second_block.instructions.as_slice() else {
            continue;
        };
        if adc.address != adc_at
            || adc.bytes.as_str() != format!("83{:02x}00", 0xd0 | register)
            || adc.status != LiftStatus::Exact
            || second_block.successors.as_slice() != [target]
            || first.successors.len() != 2
            || !first.successors.contains(&adc_at)
            || !first.successors.contains(&target)
            || preds.get(&adc_at).map(Vec::as_slice) != Some(&[first.start][..])
        {
            continue;
        }
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value:
                    Value::Binary {
                        op: BinaryOp::X86ShiftArithmeticRight,
                        left,
                        right,
                        bits: 32,
                    },
                ..
            },
            Effect::Flags { .. },
        ] = sar.effects.as_slice()
        else {
            continue;
        };
        let [
            Effect::Write {
                destination: Location::Register { slice: adc_slice },
                ..
            },
            ..,
        ] = adc.effects.as_slice()
        else {
            continue;
        };
        if !matches!(**right, Value::Constant { value: 1, .. })
            || slice.bits != 32
            || slice.low_bit != 0
            || adc_slice.root != slice.root
            || !flags_dead_from(ir, &index, target)
        {
            continue;
        }
        places.push((position, second, (**left).clone()));
    }
    for (position, second, left) in &places {
        let block = &mut ir.blocks[*position];
        let sar_at = block.instructions.len() - 2;
        if let Effect::Write { value, .. } = &mut block.instructions[sar_at].effects[0] {
            *value = Value::MipsDivide {
                left: Box::new(left.clone()),
                right: Box::new(Value::Constant { value: 2, bits: 32 }),
                signed: true,
                remainder: false,
            };
        }
        ir.blocks[*second].instructions[0].effects = vec![Effect::Nop];
    }
    places.len()
}

/// Whether no path from `start` reads the six flags before an instruction
/// writes all of them. Calls and returns count as writes. A path that
/// cannot be followed, an unknown block or more than `MAX_FLAG_BLOCKS`
/// blocks counts as a read.
fn flags_dead_from(ir: &FunctionIr, index: &HashMap<u64, usize>, start: u64) -> bool {
    let mut work = vec![start];
    let mut seen = HashSet::new();
    while let Some(address) = work.pop() {
        if !seen.insert(address) {
            continue;
        }
        if seen.len() > MAX_FLAG_BLOCKS {
            return false;
        }
        let Some(&position) = index.get(&address) else {
            return false;
        };
        let block = &ir.blocks[position];
        let mut killed = false;
        for instruction in &block.instructions {
            let Some(bytes) = crate::ir::decode_hex(instruction.bytes.as_str()) else {
                return false;
            };
            let decoded =
                Decoder::with_ip(32, &bytes, instruction.address, DecoderOptions::NONE).decode();
            if decoded.is_invalid() || decoded.rflags_read() & SIX_FLAGS != 0 {
                return false;
            }
            if decoded.rflags_modified() & SIX_FLAGS == SIX_FLAGS {
                killed = true;
                break;
            }
            match decoded.flow_control() {
                FlowControl::Next | FlowControl::UnconditionalBranch => {}
                FlowControl::Return | FlowControl::Call | FlowControl::IndirectCall => {
                    killed = true;
                    break;
                }
                _ => return false,
            }
        }
        if !killed {
            if block.successors.is_empty() {
                return false;
            }
            work.extend(block.successors.iter().copied());
        }
    }
    true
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
    use crate::ir::{FlagRule, InstructionIr, IrBlock, RegisterSlice};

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

    fn register(root: &str) -> RegisterSlice {
        RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits: 32,
        }
    }

    fn exact(address: u64, bytes: &str, effects: Vec<Effect>) -> InstructionIr {
        InstructionIr {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: bytes.into(),
            status: LiftStatus::Exact,
            effects,
            pe_import: None,
        }
    }

    /// The effects the lifter gives `sar root, 1` and `adc root, 0`.
    fn sar_effects(root: &str) -> Vec<Effect> {
        let read = Value::Read {
            location: Box::new(Location::Register {
                slice: register(root),
            }),
        };
        let one = Value::Constant { value: 1, bits: 8 };
        vec![
            Effect::Write {
                destination: Location::Register {
                    slice: register(root),
                },
                value: Value::Binary {
                    op: BinaryOp::X86ShiftArithmeticRight,
                    left: Box::new(read.clone()),
                    right: Box::new(one.clone()),
                    bits: 32,
                },
                zero_extend_upper: false,
            },
            Effect::Flags {
                op: BinaryOp::X86ShiftArithmeticRight,
                rule: FlagRule::X86Shift,
                left: read,
                right: one,
                bits: 32,
            },
        ]
    }

    fn adc_effects(root: &str) -> Vec<Effect> {
        let read = Value::Read {
            location: Box::new(Location::Register {
                slice: register(root),
            }),
        };
        let zero = Value::Constant { value: 0, bits: 32 };
        vec![
            Effect::Write {
                destination: Location::Register {
                    slice: register(root),
                },
                value: Value::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(read.clone()),
                    right: Box::new(zero.clone()),
                    bits: 32,
                },
                zero_extend_upper: false,
            },
            Effect::Flags {
                op: BinaryOp::Add,
                rule: FlagRule::X86AddCarry,
                left: read,
                right: zero,
                bits: 32,
            },
        ]
    }

    fn block(start: u64, instructions: Vec<InstructionIr>, successors: Vec<u64>) -> IrBlock {
        IrBlock {
            start,
            successors,
            instructions,
        }
    }

    /// A Delphi function `sar <sar_hex>; jns +3; adc <adc_hex>` on `root`
    /// (the adc uses `adc_root`) at 0x1000, then `after_hex` at the jns
    /// target. An `after` that is not a `ret` falls through to one. With
    /// `second_pred`, a block outside the place also enters the adc.
    fn halving(
        sar_hex: &str,
        adc_root: &str,
        adc_hex: &str,
        after_hex: &str,
        second_pred: bool,
    ) -> FunctionIr {
        let (sar, jns) = (0x1000u64, 0x1000 + (sar_hex.len() / 2) as u64);
        let adc = jns + 2;
        let target = adc + 3;
        let jns_inst = exact(jns, "7903", vec![Effect::Nop]);
        let adc_inst = exact(adc, adc_hex, adc_effects(adc_root));
        let mut blocks = vec![
            block(
                sar,
                vec![exact(sar, sar_hex, sar_effects("eax")), jns_inst],
                vec![adc, target],
            ),
            block(adc, vec![adc_inst], vec![target]),
            block(
                target,
                vec![exact(target, after_hex, vec![Effect::Nop])],
                if after_hex == "c3" {
                    Vec::new()
                } else {
                    vec![target + 2]
                },
            ),
        ];
        if after_hex != "c3" {
            blocks.push(block(
                target + 2,
                vec![exact(target + 2, "c3", vec![Effect::Nop])],
                Vec::new(),
            ));
        }
        if second_pred {
            blocks.push(block(
                0x0ff0,
                vec![exact(0x0ff0, "90", vec![Effect::Nop])],
                vec![adc],
            ));
        }
        let mut ir = sample(Some(0));
        ir.blocks = blocks;
        ir
    }

    fn halved(ir: &FunctionIr) -> (&Effect, &Effect) {
        let first = &ir.blocks[0].instructions[0].effects[0];
        let adc = &ir.blocks[1].instructions[0].effects;
        (first, &adc[0])
    }

    #[test]
    fn the_halving_pair_becomes_the_quotient_and_a_nop() {
        let mut ir = halving("d1f8", "eax", "83d000", "c3", false);
        assert_eq!(bound_unmodeled(&mut ir), 1);
        let (sar, adc) = halved(&ir);
        assert!(matches!(
            sar,
            Effect::Write {
                value: Value::MipsDivide {
                    signed: true,
                    remainder: false,
                    right,
                    ..
                },
                ..
            } if **right == Value::Constant { value: 2, bits: 32 }
        ));
        assert!(matches!(adc, Effect::Nop));
        assert_eq!(ir.blocks[1].instructions[0].status, LiftStatus::Exact);
        // The sar keeps its flags on the old value.
        assert!(matches!(
            ir.blocks[0].instructions[0].effects.get(1),
            Some(Effect::Flags {
                op: BinaryOp::X86ShiftArithmeticRight,
                ..
            })
        ));
    }

    #[test]
    fn a_test_that_clears_the_flags_also_ends_their_reach() {
        // `test eax,eax` clears CF and OF and sets the rest, so the adc's
        // flags are dead and the pair folds.
        let mut ir = halving("d1f8", "eax", "83d000", "85c0", false);
        assert_eq!(bound_unmodeled(&mut ir), 1);
        let (sar, adc) = halved(&ir);
        assert!(matches!(
            sar,
            Effect::Write {
                value: Value::MipsDivide { .. },
                ..
            }
        ));
        assert!(matches!(adc, Effect::Nop));
    }

    #[test]
    fn other_register_count_two_second_predecessor_and_flags_read_are_left_alone() {
        let untouched = |ir: &FunctionIr| {
            let (sar, adc) = halved(ir);
            assert!(matches!(
                sar,
                Effect::Write {
                    value: Value::Binary { .. },
                    ..
                }
            ));
            assert!(matches!(adc, Effect::Write { .. }));
        };
        // The adc on another register.
        let mut other = halving("d1f8", "ecx", "83d100", "c3", false);
        assert_eq!(bound_unmodeled(&mut other), 0);
        untouched(&other);
        // Count 2 is not a division by two.
        let mut count = halving("c1f802", "eax", "83d000", "c3", false);
        assert_eq!(bound_unmodeled(&mut count), 0);
        untouched(&count);
        // Another block enters the adc.
        let mut second = halving("d1f8", "eax", "83d000", "c3", true);
        assert_eq!(bound_unmodeled(&mut second), 0);
        untouched(&second);
        // A conditional jump reads the flags the adc leaves.
        let mut read = halving("d1f8", "eax", "83d000", "7400", false);
        assert_eq!(bound_unmodeled(&mut read), 0);
        untouched(&read);
    }

    #[test]
    fn the_pair_is_the_truncated_halving_for_the_listed_values() {
        // The lifted sar and adc, with the carry the shift leaves.
        let original = |x: i32| {
            let shifted = x >> 1;
            if shifted < 0 {
                shifted + (x & 1)
            } else {
                shifted
            }
        };
        for x in [0, 1, -1, -2, -3, i32::MIN, i32::MAX] {
            assert_eq!(original(x), x / 2, "x = {x}");
        }
    }
}
