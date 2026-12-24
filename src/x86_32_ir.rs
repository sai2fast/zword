//! Scalar effects for 32-bit x86, including explicit FS and GS memory operands.

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};

use super::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule,
    I386_ABI_IR_SCHEMA_VERSION, I386_INTEGER_IR_SCHEMA_VERSION, I386_SEGMENT_IR_SCHEMA_VERSION,
    InstructionIr, LiftStatus, Location, RegisterSlice, SelectCondition, Value, X86BitCountOp,
    X86BitUpdate, binary, binary_constant, decode_hex_into, location_bits, opaque,
    operand_immediate, read, unsupported, x86_core,
};
use crate::analysis::InstructionRecord;

#[path = "x86_32_arithmetic.rs"]
mod arithmetic;
#[path = "x87_ir.rs"]
mod x87_ir;

/// An x87 instruction with `depth` stack registers in use before it.
pub(super) fn x87(
    instruction: &Instruction,
    depth: u8,
    truncate: bool,
    numbers: &[(u64, Vec<u8>)],
) -> Option<Vec<Effect>> {
    let effect = crate::x87_stack::stack_effect(instruction)??;
    x87_ir::lift(instruction, depth, truncate, effect, numbers)
}

/// `sahf`, which the 32-bit lifter leaves unmodeled for other images.
pub(super) fn store_flags(instruction: &Instruction) -> Option<Vec<Effect>> {
    (instruction.mnemonic() == Mnemonic::Sahf).then(|| {
        vec![Effect::Flags {
            op: BinaryOp::Or,
            rule: FlagRule::X86StoreAh,
            left: read(Location::Register {
                slice: RegisterSlice {
                    root: "eax".into(),
                    low_bit: 8,
                    bits: 8,
                },
            }),
            right: Value::Constant { value: 0, bits: 8 },
            bits: 8,
        }]
    })
}

/// A `bt`, `bts`, `btr` or `btc` of 32-bit code, with CF the tested bit.
///
/// Memory with a register index `n` names bit `n & 31` of the dword at
/// `m + 4 * (n sar 5)`. That is bit `n & 7` of the byte at `m + (n sar 3)`,
/// and the byte is what this models: `n sar 3` is bits 3 to 31 of the
/// register, sign-extended, so it is a plain index of the address. Only an
/// operand without an index and a segment of its own has room for it.
pub(super) fn bit_test(instruction: &Instruction) -> Option<Vec<Effect>> {
    let update = match instruction.mnemonic() {
        Mnemonic::Bt => None,
        Mnemonic::Bts => Some(X86BitUpdate::Set),
        Mnemonic::Btr => Some(X86BitUpdate::Reset),
        Mnemonic::Btc => Some(X86BitUpdate::Complement),
        _ => return None,
    };
    if instruction.has_lock_prefix() || instruction.op_count() != 2 {
        return None;
    }
    let operands = Operands {
        instruction,
        model_segments: true,
    };
    let mut target = operands.location(0)?;
    let mut bits = location_bits(&target);
    if !matches!(bits, 16 | 32) {
        return None;
    }
    let index = match instruction.op1_kind() {
        OpKind::Immediate8 => Value::Constant {
            value: u64::from(instruction.immediate8()),
            bits: 8,
        },
        OpKind::Register => {
            let slice = register_slice(instruction.op1_register())?;
            if u16::from(slice.bits) != bits {
                return None;
            }
            if let Location::Memory { address, .. } = &target {
                let mut parts = address.clone().into_parts();
                if bits != 32
                    || parts.segment.is_some()
                    || parts.index.is_some()
                    || parts.address_bits != 32
                {
                    return None;
                }
                if let Some(absolute) = parts.absolute.take() {
                    parts.displacement = i64::try_from(absolute).ok()?;
                }
                parts.index = Some(RegisterSlice {
                    root: slice.root.clone(),
                    low_bit: 3,
                    bits: 29,
                });
                parts.index_signed = true;
                parts.scale = 1;
                bits = 8;
                target = Location::Memory {
                    address: EffectiveAddress::from(parts),
                    bits,
                };
            }
            read(Location::Register { slice })
        }
        _ => return None,
    };
    if matches!(target, Location::Register { .. }) {
        return Some(vec![Effect::X86BitTest {
            target,
            index,
            update,
            bits,
        }]);
    }
    let constant = |value| Value::Constant { value, bits };
    let mask = match index {
        Value::Constant { value, .. } => constant(1 << (value % u64::from(bits))),
        index => binary(
            BinaryOp::ShiftLeft,
            constant(1),
            binary(BinaryOp::And, index, constant(u64::from(bits) - 1), bits),
            bits,
        ),
    };
    let before = read(target.clone());
    let mut effects = vec![Effect::Flags {
        op: BinaryOp::And,
        rule: FlagRule::X86TestedBit,
        left: before.clone(),
        right: mask.clone(),
        bits,
    }];
    if let Some(update) = update {
        let all = u64::MAX >> (64 - bits);
        let value = match update {
            X86BitUpdate::Set => binary(BinaryOp::Or, before, mask, bits),
            X86BitUpdate::Reset => {
                let kept = binary(BinaryOp::Xor, mask, constant(all), bits);
                binary(BinaryOp::And, before, kept, bits)
            }
            X86BitUpdate::Complement => binary(BinaryOp::Xor, before, mask, bits),
        };
        effects.push(Effect::Write {
            destination: target,
            value,
            zero_extend_upper: false,
        });
    }
    Some(effects)
}

/// `lock inc` or `lock dec` on memory: the effects of the instruction
/// without its prefix.
pub(super) fn locked_counter(instruction: &Instruction) -> Option<Vec<Effect>> {
    if !instruction.has_lock_prefix()
        || instruction.op0_kind() != OpKind::Memory
        || !matches!(instruction.mnemonic(), Mnemonic::Inc | Mnemonic::Dec)
    {
        return None;
    }
    let mut unlocked = *instruction;
    unlocked.set_has_lock_prefix(false);
    let (status, effects) = lift(&unlocked, I386_ABI_IR_SCHEMA_VERSION);
    (status == LiftStatus::Exact).then_some(effects)
}

pub(super) fn lift_record(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    lift_record_with_leavew(record, schema_version, false)
}

pub(super) fn lift_record_with_leavew(
    record: &InstructionRecord,
    schema_version: u32,
    leavew: bool,
) -> InstructionIr {
    let mut bytes = [0; 15];
    let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
        return opaque(record, "invalid source byte encoding");
    };
    if length == 0 || length > bytes.len() || length != record.size as usize {
        return opaque(
            record,
            "source byte length does not match instruction record",
        );
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    if instruction.is_invalid()
        || instruction.len() != length
        || record.address > u64::from(u32::MAX)
    {
        return opaque(
            record,
            "source bytes do not decode to the recorded 32-bit instruction",
        );
    }
    let (status, effects) = if let Some(target) = fake_return_target(record, &instruction) {
        // A Delphi `try`/`finally` `ret` (flow "branch"): it pops the return
        // address and jumps to the code after the block.
        (
            LiftStatus::Exact,
            vec![
                adjust_stack_pointer(BinaryOp::Add, 4),
                Effect::Branch {
                    target: ControlTarget::Direct { address: target },
                    condition: None,
                },
            ],
        )
    } else if leavew && super::is_x86_leavew(record, &instruction) {
        (
            LiftStatus::Exact,
            x86_core::leave_with_operand(
                full_register("ebp"),
                full_register("esp"),
                register_slice(Register::BP).expect("BP is a general-purpose register"),
            ),
        )
    } else {
        lift(&instruction, schema_version)
    };
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

/// The continuation of a `ret` record that the analysis marked as a
/// Delphi `try`/`finally` jump (flow "branch", one successor).
fn fake_return_target(record: &InstructionRecord, instruction: &Instruction) -> Option<u64> {
    if record.flow != "branch" || instruction.code() != Code::Retnd || record.size != 1 {
        return None;
    }
    match record.successors.as_slice() {
        [target] => Some(*target),
        _ => None,
    }
}

fn lift(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    if instruction.has_lock_prefix()
        || instruction.has_rep_prefix()
        || instruction.has_repne_prefix()
    {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    let operands = Operands {
        instruction,
        model_segments: schema_version >= I386_SEGMENT_IR_SCHEMA_VERSION,
    };
    match instruction.flow_control() {
        FlowControl::ConditionalBranch
            if instruction.condition_code() != ConditionCode::None
                && instruction.op0_kind() == OpKind::NearBranch32 =>
        {
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: direct_target(instruction),
                    condition: Some(format!("{:?}", instruction.condition_code())),
                }],
            );
        }
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
            let target = match (instruction.code(), instruction.op0_kind()) {
                (_, OpKind::NearBranch32) => Some(direct_target(instruction)),
                (Code::Jmp_rm32, OpKind::Register | OpKind::Memory) => operands
                    .value(0, 32)
                    .map(|value| ControlTarget::Indirect { value }),
                _ => None,
            };
            return match target {
                Some(target) => (
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target,
                        condition: None,
                    }],
                ),
                None => unsupported("branch target is not modeled"),
            };
        }
        FlowControl::Call if instruction.op0_kind() == OpKind::NearBranch32 => {
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: direct_target(instruction),
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        // From IR schema 49 a call through a register or memory operand has
        // the shape of the direct call; `crate::x86_32_abi` models both.
        FlowControl::IndirectCall
            if schema_version >= I386_ABI_IR_SCHEMA_VERSION
                && instruction.code() == Code::Call_rm32 =>
        {
            let Some(value) = operands.value(0, 32) else {
                return unsupported("call target operand is not modeled for 32-bit x86");
            };
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: ControlTarget::Indirect { value },
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::Return => {
            let stack_pop_bytes = match instruction.code() {
                Code::Retnd => 0,
                Code::Retnd_imm16 => instruction.immediate16(),
                _ => return unsupported("return form is not modeled for 32-bit x86"),
            };
            return (LiftStatus::Exact, vec![Effect::Return { stack_pop_bytes }]);
        }
        FlowControl::Next => {}
        _ => return unsupported("control flow form is not modeled for 32-bit x86"),
    }

    let effects = match instruction.mnemonic() {
        Mnemonic::Nop => Some(vec![Effect::Nop]),
        Mnemonic::Mov => lift_mov(operands),
        Mnemonic::Movsx | Mnemonic::Movzx => lift_extend(operands),
        Mnemonic::Lea => lift_lea(operands),
        Mnemonic::Push => lift_push(operands),
        Mnemonic::Pop => lift_pop(operands),
        Mnemonic::Leave if instruction.code() == Code::Leaved => Some(lift_leave()),
        Mnemonic::Add => lift_binary(operands, BinaryOp::Add, FlagRule::X86Add, true),
        Mnemonic::Sub => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, true),
        Mnemonic::Cmp => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, false),
        Mnemonic::Test => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, false),
        Mnemonic::And => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, true),
        Mnemonic::Or => lift_binary(operands, BinaryOp::Or, FlagRule::X86Logic, true),
        Mnemonic::Xor => lift_binary(operands, BinaryOp::Xor, FlagRule::X86Logic, true),
        _ if schema_version >= I386_INTEGER_IR_SCHEMA_VERSION => lift_integer(operands),
        _ => None,
    };
    match effects {
        Some(effects) => (LiftStatus::Exact, effects),
        None => unsupported("instruction or operand form is not modeled for 32-bit x86"),
    }
}

fn lift_integer(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    use Mnemonic::*;
    match instruction.mnemonic() {
        Inc | Dec | Neg | Not => lift_unary(operands),
        Imul => lift_imul(operands),
        Xchg => lift_xchg(operands),
        Bsf | Bsr => lift_bit_scan(operands),
        Cbw => lift_sign_extension(Register::AL, Register::AX),
        Cwde => lift_sign_extension(Register::AX, Register::EAX),
        Cwd => lift_sign_extension(Register::AX, Register::DX),
        Cdq => lift_sign_extension(Register::EAX, Register::EDX),
        Seto | Setno | Setb | Setae | Sete | Setne | Setbe | Seta | Sets | Setns | Setp | Setnp
        | Setl | Setge | Setle | Setg => lift_conditional(operands, true),
        Cmovo | Cmovno | Cmovb | Cmovae | Cmove | Cmovne | Cmovbe | Cmova | Cmovs | Cmovns
        | Cmovp | Cmovnp | Cmovl | Cmovge | Cmovle | Cmovg => lift_conditional(operands, false),
        _ => arithmetic::lift(operands),
    }
}

fn lift_unary(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let value = read(destination.clone());
    let one = Value::Constant { value: 1, bits };
    let (op, left, right, rule) = match instruction.mnemonic() {
        Mnemonic::Inc => (BinaryOp::Add, value, one, Some(FlagRule::X86Increment)),
        Mnemonic::Dec => (BinaryOp::Subtract, value, one, Some(FlagRule::X86Decrement)),
        Mnemonic::Neg => (
            BinaryOp::Subtract,
            Value::Constant { value: 0, bits },
            value,
            Some(FlagRule::X86Subtract),
        ),
        Mnemonic::Not => (
            BinaryOp::Xor,
            value,
            Value::Constant {
                value: u64::from(u32::MAX) >> (32 - bits),
                bits,
            },
            None,
        ),
        _ => return None,
    };
    Some(arithmetic_effects32(destination, op, left, right, rule))
}

fn lift_imul(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let operand_count = instruction.op_count();
    if !matches!(operand_count, 2 | 3) {
        return None;
    }
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let bits = location_bits(&destination);
    let left = operands.value(operand_count - 2, bits)?;
    let right = operands.value(operand_count - 1, bits)?;
    Some(arithmetic_effects32(
        destination,
        BinaryOp::Multiply,
        left,
        right,
        Some(FlagRule::X86SignedMultiply),
    ))
}

/// How the high half of a dividend (EDX) follows from its low half (EAX).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DividendHigh {
    /// Zero, before `div`.
    Zero,
    /// The sign of EAX (`cdq`), before `idiv`.
    Sign,
}

/// One-operand `mul`, `imul`, `div` and `idiv` of 32 bits. A divide needs a
/// dividend that is EAX alone (`high`); then its quotient and remainder are
/// the plain 32-bit ones, or it faults and nothing after it runs. The flags
/// are left unknown: a divide leaves them undefined, and compilers do not
/// use the ones a wide multiply sets.
pub(super) fn wide_arithmetic(
    instruction: &Instruction,
    high: Option<DividendHigh>,
) -> Option<Vec<Effect>> {
    let operand = Operands {
        instruction,
        model_segments: true,
    }
    .value(0, 32)?;
    let register = |root: &str| Location::Register {
        slice: full_register(root),
    };
    let eax = || read(register("eax"));
    let (low, upper) = match (instruction.code(), high) {
        (Code::Mul_rm32 | Code::Imul_rm32, _) => {
            let signed = instruction.code() == Code::Imul_rm32;
            let wide = |value: Value| Value::Extend {
                value: Box::new(value),
                bits: 64,
                signed,
            };
            let product = binary(BinaryOp::Multiply, wide(eax()), wide(operand.clone()), 64);
            (
                binary(BinaryOp::Multiply, eax(), operand, 32),
                // The outer operation keeps the low 32 bits of the shift.
                binary_constant(
                    BinaryOp::Or,
                    binary_constant(BinaryOp::ShiftRight, product, 32, 64),
                    0,
                    32,
                ),
            )
        }
        (Code::Div_rm32, Some(DividendHigh::Zero))
        | (Code::Idiv_rm32, Some(DividendHigh::Sign)) => {
            let half = |remainder| Value::MipsDivide {
                left: Box::new(eax()),
                right: Box::new(operand.clone()),
                signed: instruction.code() == Code::Idiv_rm32,
                remainder,
            };
            (half(false), half(true))
        }
        _ => return None,
    };
    Some(vec![
        write(register("eax"), low),
        write(register("edx"), upper),
        Effect::BoundedOpaque {
            reason: super::I386_WIDE_FLAGS.to_owned(),
            registers: Vec::new(),
            segment_bases: Vec::new(),
            flags: true,
            direction_flag: false,
            memory: false,
        },
    ])
}

/// `xchg` of a register and memory. The implicit lock is not modeled: a
/// Delphi prologue uses it to save a register argument and end up with the
/// register it borrowed as a counter.
pub(super) fn exchange_memory(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.mnemonic() != Mnemonic::Xchg || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let operands = Operands {
        instruction,
        model_segments: true,
    };
    let memory @ Location::Memory { .. } = operands.location(0)? else {
        return None;
    };
    let register = operands.location(1)?;
    Some(vec![
        write(memory.clone(), read(register.clone())),
        write(register, read(memory)),
    ])
}

/// A move, store, load, compare or scan of a string, by EDI and ESI. One
/// plain move or store is a load and a store; its direction is up, which
/// every Delphi routine finds and leaves.
pub(super) fn string(instruction: &Instruction) -> Option<Vec<Effect>> {
    use super::{X86Repeat, X86StringOp};
    let (op, bits) = x86_core::string_form(instruction.code())?;
    if instruction.has_lock_prefix()
        || matches!(instruction.segment_prefix(), Register::FS | Register::GS)
        || (0..instruction.op_count()).any(|operand| {
            !matches!(
                instruction.op_kind(operand),
                OpKind::Register | OpKind::MemorySegESI | OpKind::MemoryESEDI
            )
        })
    {
        return None;
    }
    let repeat = match (instruction.has_rep_prefix(), instruction.has_repne_prefix()) {
        (false, false) => X86Repeat::None,
        (true, false) if op.compares() => X86Repeat::WhileEqual,
        (true, false) => X86Repeat::Count,
        (false, true) if op.compares() => X86Repeat::WhileNotEqual,
        _ => return None,
    };
    if repeat == X86Repeat::None && op.writes_memory() {
        let advance = |root: &str| {
            let register = Location::Register {
                slice: full_register(root),
            };
            let next = binary_constant(
                BinaryOp::Add,
                read(register.clone()),
                u64::from(bits / 8),
                32,
            );
            write(register, next)
        };
        let mut effects = Vec::new();
        let value = if op == X86StringOp::Move {
            effects.push(advance("esi"));
            read(stack_memory("esi", bits, 0))
        } else {
            read(Location::Register {
                slice: RegisterSlice {
                    bits: bits as u8,
                    ..full_register("eax")
                },
            })
        };
        effects.push(advance("edi"));
        effects.push(write(stack_memory("edi", bits, 0), value));
        return Some(effects);
    }
    Some(vec![Effect::X86String {
        op,
        element_bits: bits,
        repeat,
        i386: true,
    }])
}

/// The register that stands for the x87 state. Its value is never known.
const FPU: &str = "fpu";

/// An x87 instruction or a store of the control or status word. The state
/// itself is not modeled; a store of up to 64 bits writes its one operand
/// with a value taken from that state. `bounded` is the effect without this.
pub(super) fn fpu_effects(instruction: &Instruction, bounded: Effect) -> Vec<Effect> {
    let Effect::BoundedOpaque {
        reason,
        mut registers,
        segment_bases,
        flags,
        direction_flag,
        memory,
    } = bounded
    else {
        return vec![bounded];
    };
    let bits = instruction.memory_size().size() * 8;
    let slice = |bits: usize| RegisterSlice {
        bits: bits as u8,
        ..full_register(FPU)
    };
    let store = (memory
        && instruction.op0_kind() == OpKind::Memory
        && !matches!(instruction.segment_prefix(), Register::FS | Register::GS)
        && matches!(bits, 16 | 32 | 64))
    .then(|| effective_address(instruction, None))
    .flatten()
    .map(|address| {
        let destination = Location::Memory {
            address,
            bits: bits as u16,
        };
        let value = read(Location::Register { slice: slice(bits) });
        write(destination, value)
    });
    registers.push(FPU.to_owned());
    let mut effects = vec![Effect::BoundedOpaque {
        reason,
        registers,
        segment_bases,
        flags,
        direction_flag,
        memory: memory && store.is_none(),
    }];
    effects.extend(store);
    effects
}

fn lift_xchg(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let first = operands.location(0)?;
    let second = operands.location(1)?;
    let (Location::Register { slice: left }, Location::Register { slice: right }) =
        (&first, &second)
    else {
        // The memory form is implicitly locked.
        return None;
    };
    Some(x86_core::exchange_registers(left.clone(), right.clone()))
}

fn lift_bit_scan(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let Location::Register { slice: destination } = operands.location(0)? else {
        return None;
    };
    let source = operands.value(1, u16::from(destination.bits))?;
    let op = if instruction.mnemonic() == Mnemonic::Bsf {
        X86BitCountOp::ForwardScan
    } else {
        X86BitCountOp::ReverseScan
    };
    Some(vec![Effect::X86BitCount {
        op,
        destination,
        source,
    }])
}

fn lift_sign_extension(low: Register, high: Register) -> Option<Vec<Effect>> {
    Some(x86_core::sign_extend_register(
        register_slice(low)?,
        register_slice(high)?,
    ))
}

fn lift_conditional(operands: Operands<'_>, set_byte: bool) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let (when_true, when_false) = if set_byte {
        (
            Value::Constant { value: 1, bits },
            Value::Constant { value: 0, bits },
        )
    } else {
        (operands.value(1, bits)?, read(destination.clone()))
    };
    let condition = SelectCondition::X86 {
        code: format!("{:?}", operands.instruction.condition_code()),
    };
    Some(vec![write(
        destination,
        Value::Select {
            condition,
            when_true: Box::new(when_true),
            when_false: Box::new(when_false),
            bits,
        },
    )])
}

fn lift_mov(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let value = operands.value(1, location_bits(&destination))?;
    Some(vec![write(destination, value)])
}

fn lift_extend(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let source = operands.location(1)?;
    let bits = location_bits(&destination);
    let value = Value::Extend {
        value: Box::new(read(source)),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Movsx,
    };
    Some(vec![write(destination, value)])
}

fn lift_lea(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let address = effective_address(instruction, None)?;
    let bits = location_bits(&destination);
    Some(vec![write(destination, Value::Address { address, bits })])
}

fn lift_binary(
    operands: Operands<'_>,
    op: BinaryOp,
    rule: FlagRule,
    writes_result: bool,
) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let right = operands.value(1, bits)?;
    if writes_result {
        Some(arithmetic_effects32(
            destination,
            op,
            left,
            right,
            Some(rule),
        ))
    } else {
        Some(vec![Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        }])
    }
}

fn arithmetic_effects32(
    destination: Location,
    op: BinaryOp,
    left: Value,
    right: Value,
    rule: Option<FlagRule>,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    match rule {
        Some(rule) => vec![
            write(destination, binary(op, left.clone(), right.clone(), bits)),
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            },
        ],
        None => vec![write(destination, binary(op, left, right, bits))],
    }
}

fn lift_push(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = -instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let value = operands.value(0, bits)?;
    Some(vec![
        write(stack_memory("esp", bits, -i64::from(bytes)), value),
        adjust_stack_pointer(BinaryOp::Subtract, bytes as u64),
    ])
}

fn lift_pop(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let mut destination = operands.location(0)?;
    if location_bits(&destination) != bits {
        return None;
    }
    let mut effects = Vec::with_capacity(2);
    match &mut destination {
        Location::Register { slice } if slice.root == "esp" => {
            if slice.bits != 32 {
                return None;
            }
            // The load replaces the incremented stack pointer.
        }
        Location::Memory { address, .. } => {
            // POP addresses its destination using the incremented ESP.
            if address.base.as_ref().is_some_and(|base| base.root == "esp") {
                address.displacement += i64::from(bytes);
            }
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
        Location::Register { .. } => {
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
    }
    effects.push(write(destination, read(stack_memory("esp", bits, 0))));
    Some(effects)
}

fn lift_leave() -> Vec<Effect> {
    x86_core::leave(full_register("ebp"), full_register("esp"))
}

fn adjust_stack_pointer(op: BinaryOp, bytes: u64) -> Effect {
    let stack_pointer = Location::Register {
        slice: full_register("esp"),
    };
    write(
        stack_pointer.clone(),
        binary_constant(op, read(stack_pointer), bytes, 32),
    )
}

/// An instruction (or a loop) that writes these registers and moves the stack
/// pointer by a known amount. One instruction can only store one value, so
/// what a push stores is not said. It is no write of modeled memory: the
/// words below the stack pointer hold nothing a later load could have found,
/// and such a load stays unknown.
pub(super) fn stack_move(reason: &str, registers: &[&str], bytes: i64) -> Vec<Effect> {
    let op = if bytes < 0 {
        BinaryOp::Subtract
    } else {
        BinaryOp::Add
    };
    vec![
        Effect::BoundedOpaque {
            reason: reason.to_owned(),
            registers: registers.iter().map(|&root| root.to_owned()).collect(),
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory: false,
        },
        adjust_stack_pointer(op, bytes.unsigned_abs()),
    ]
}

fn stack_memory(base: &str, bits: u16, displacement: i64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            base: Some(full_register(base)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: 32,
            linear_bits: None,
            absolute: None,
        }),
        bits,
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn direct_target(instruction: &Instruction) -> ControlTarget {
    ControlTarget::Direct {
        address: instruction.near_branch_target(),
    }
}

#[derive(Clone, Copy)]
struct Operands<'a> {
    instruction: &'a Instruction,
    model_segments: bool,
}

impl Operands<'_> {
    fn value(self, operand: u32, bits: u16) -> Option<Value> {
        match self.location(operand) {
            Some(location) => (location_bits(&location) == bits).then(|| read(location)),
            None => operand_immediate(self.instruction, operand, bits),
        }
    }

    fn location(self, operand: u32) -> Option<Location> {
        let instruction = self.instruction;
        match instruction.op_kind(operand) {
            OpKind::Register => Some(Location::Register {
                slice: register_slice(instruction.op_register(operand))?,
            }),
            OpKind::Memory => {
                let segment = match instruction.segment_prefix() {
                    Register::FS if self.model_segments => Some("fs"),
                    Register::GS if self.model_segments => Some("gs"),
                    Register::FS | Register::GS => return None,
                    _ => None,
                };
                let bits = instruction.memory_size().size().checked_mul(8)?;
                if !matches!(bits, 8 | 16 | 32) {
                    return None;
                }
                Some(Location::Memory {
                    address: effective_address(instruction, segment)?,
                    bits: bits as u16,
                })
            }
            _ => None,
        }
    }
}

fn effective_address(instruction: &Instruction, segment: Option<&str>) -> Option<EffectiveAddress> {
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let raw_displacement = instruction.memory_displacement32();
    let (address_bits, displacement, absolute) = match base.as_ref().or(index.as_ref()) {
        Some(register) if register.bits == 16 => (16, i64::from(raw_displacement as i16), None),
        Some(register) if register.bits == 32 => (32, i64::from(raw_displacement as i32), None),
        Some(_) => return None,
        None => match instruction.memory_displ_size() {
            2 => (16, 0, Some(u64::from(raw_displacement as u16))),
            4 => (32, 0, Some(u64::from(raw_displacement))),
            _ => return None,
        },
    };
    Some(EffectiveAddress::from(EffectiveAddressParts {
        segment: segment.map(str::to_owned),
        base,
        index,
        index_signed: false,
        scale: instruction.memory_index_scale(),
        displacement,
        address_bits,
        linear_bits: segment.map(|_| 32),
        absolute,
    }))
}

fn register_slice(register: Register) -> Option<RegisterSlice> {
    let root = match register.full_register32() {
        Register::EAX => "eax",
        Register::ECX => "ecx",
        Register::EDX => "edx",
        Register::EBX => "ebx",
        Register::ESP => "esp",
        Register::EBP => "ebp",
        Register::ESI => "esi",
        Register::EDI => "edi",
        _ => return None,
    };
    let bits = (register.size() * 8) as u8;
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let low_bit = if matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    ) {
        8
    } else {
        0
    };
    Some(RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    })
}

fn full_register(root: &str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift_hex(bytes: &str) -> InstructionIr {
        lift_hex_for_schema(bytes, I386_INTEGER_IR_SCHEMA_VERSION)
    }

    fn lift_hex_for_schema(bytes: &str, schema_version: u32) -> InstructionIr {
        lift_record(
            &InstructionRecord {
                address: 0x401000,
                size: (bytes.len() / 2) as u32,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            schema_version,
        )
    }

    #[test]
    fn exchanges_byte_aliases_with_one_root_write_in_the_new_profile() {
        let exchanged = lift_hex("86e0");
        assert_eq!(exchanged.status, LiftStatus::Exact);
        assert!(matches!(
            exchanged.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                value: Value::ByteSwap { bits: 16, lane_bits: 16, .. },
                zero_extend_upper: false,
            }] if slice.root == "eax" && slice.low_bit == 0 && slice.bits == 16
        ));
        let old = lift_hex_for_schema("86e0", crate::ir::I386_IR_SCHEMA_VERSION);
        assert_eq!(old.status, LiftStatus::Opaque);
        assert_eq!(lift_hex("8708").status, LiftStatus::Opaque);
    }

    #[test]
    fn uses_legacy_register_roots_and_preserves_partial_slices() {
        let byte = lift_hex("b47f");
        let word = lift_hex("66b83412");
        let dword = lift_hex("b834120000");
        for (instruction, low_bit, bits) in [(byte, 8, 8), (word, 0, 16), (dword, 0, 32)] {
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    destination: Location::Register { slice },
                    zero_extend_upper: false,
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            assert_eq!(
                (slice.root.as_str(), slice.low_bit, slice.bits),
                ("eax", low_bit, bits)
            );
        }
    }

    #[test]
    fn addresses_wrap_at_the_decoded_width_and_pop_uses_incremented_esp() {
        let absolute = lift_hex("67a134f2");
        let [
            Effect::Write {
                value: Value::Read { location },
                ..
            },
        ] = absolute.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", absolute.effects);
        };
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address.address_bits, 16);
        assert_eq!(address.absolute, Some(0xf234));

        let popped = lift_hex("8f4424fc");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = popped.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", popped.effects);
        };
        assert_eq!(slice.root, "esp");
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address, destination);
        assert_eq!(destination.displacement, 0);
        assert_eq!(destination.address_bits, 32);
    }

    #[test]
    fn keeps_unmodeled_control_and_segment_effects_explicit() {
        assert_eq!(lift_hex("e800000000").status, LiftStatus::Partial);
        assert_eq!(lift_hex("c20c00").status, LiftStatus::Exact);
        assert!(matches!(
            lift_hex("c20c00").effects.as_slice(),
            [Effect::Return {
                stack_pop_bytes: 12
            }]
        ));
        for bytes in [
            "66c3",
            "cb",
            "66ff2d00000000",
            "648b0500000000",
            "e200",
            "665c",
            "90909090909090909090909090909090",
        ] {
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
    }

    #[test]
    fn segmented_operands_preserve_offset_width_and_linear_width() {
        for (bytes, segment, address_bits, absolute, base, index, displacement) in [
            ("64a130000000", "fs", 32, Some(0x30), None, None, 0),
            ("6567a134f2", "gs", 16, Some(0xf234), None, None, 0),
            ("64678b40fc", "fs", 16, None, Some("ebx"), Some("esi"), -4),
            ("658b4488fc", "gs", 32, None, Some("eax"), Some("ecx"), -4),
        ] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.bytes, bytes);
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    value: Value::Read { location },
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            let Location::Memory { address, bits: 32 } = location.as_ref() else {
                panic!("unexpected operand: {location:?}");
            };
            assert_eq!(address.segment.as_deref(), Some(segment));
            assert_eq!(address.address_bits, address_bits);
            assert_eq!(address.linear_bits, Some(32));
            assert_eq!(address.absolute, absolute);
            assert_eq!(address.displacement, displacement);
            assert_eq!(address.base.as_ref().map(|reg| reg.root.as_str()), base);
            assert_eq!(address.index.as_ref().map(|reg| reg.root.as_str()), index);
            for version in crate::ir::I386_IR_SCHEMA_VERSION..I386_SEGMENT_IR_SCHEMA_VERSION {
                let old = lift_hex_for_schema(bytes, version);
                assert_eq!(old.status, LiftStatus::Opaque);
                assert!(matches!(
                    old.effects.as_slice(),
                    [Effect::Opaque { reason }]
                        if reason == "instruction or operand form is not modeled for 32-bit x86"
                ));
            }
        }
    }

    #[test]
    fn applies_segment_only_to_the_explicit_push_or_pop_operand() {
        let push = lift_hex_for_schema("64ff3424", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(push.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Memory { address: stack, .. },
                value: Value::Read { location },
                ..
            },
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = push.effects.as_slice()
        else {
            panic!("unexpected push effects: {:?}", push.effects);
        };
        let Location::Memory {
            address: source, ..
        } = location.as_ref()
        else {
            panic!("unexpected push source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, -4);
        assert_eq!(source.segment.as_deref(), Some("fs"));
        assert_eq!(source.displacement, 0);

        let pop = lift_hex_for_schema("658f4424fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(pop.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = pop.effects.as_slice()
        else {
            panic!("unexpected pop effects: {:?}", pop.effects);
        };
        let Location::Memory { address: stack, .. } = location.as_ref() else {
            panic!("unexpected pop source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, 0);
        assert_eq!(destination.segment.as_deref(), Some("gs"));
        assert_eq!(destination.displacement, 0);
    }

    #[test]
    fn segment_prefix_does_not_change_lea_or_enable_unsupported_effects() {
        let lea = lift_hex_for_schema("64678d40fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(lea.status, LiftStatus::Exact);
        assert!(matches!(
            lea.effects.as_slice(),
            [Effect::Write { value: Value::Address { address, .. }, .. }]
                if address.segment.is_none() && address.linear_bits.is_none()
                    && address.address_bits == 16 && address.displacement == -4
        ));

        for bytes in ["648e20", "64a4", "64f0ff00", "648700", "64d320"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Opaque, "{bytes}");
        }
        for bytes in ["64ff20", "641110", "64d128", "640f9400", "650f4400"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Exact, "{bytes}");
        }
        let branch = lift_hex("64ff20");
        assert!(matches!(
            branch.effects.as_slice(),
            [Effect::Opaque { reason }] if reason == "branch target is not modeled"
        ));
    }
}
