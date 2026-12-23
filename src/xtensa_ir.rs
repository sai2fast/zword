//! Xtensa semantics for zword IR, from the "Xtensa Instruction Set
//! Architecture (ISA) Reference Manual" (core ISA, Code Density, Windowed
//! Registers, MUL16/MUL32, DIV32, MINMAX, SEXT, NSA, conditional moves).
//!
//! Registers: `xt_a0`..`xt_a15` (32 bits) and the shift amount register
//! `xt_sar`. A function's registers are its own window: the windowed ABI's
//! rotation happens at its calls, so `call8` is an `AbiCall` under the
//! call-site convention `xtensa_call8` (the callee's `a2..a7` are this
//! function's `a10..a15`, its result comes back in `a10`, and `a0..a7`
//! survive the call), and `entry a1, n` allocates the frame (`a1 -= n`).
//! The call0 ABI's `call0` is an `AbiCall` under `xtensa_call0` (arguments
//! and result in `a2..`, `a12..a15` and `a1` preserved). Memory is
//! little-endian.
//!
//! Exact: arithmetic, logic, shifts (with SAR), `extui`, loads and stores of
//! every width, `l32r` (a load of the literal's address), compares and
//! branches, conditional moves, `min`/`max`, `sext`, `nsau`, multiplies,
//! `entry`, returns and jumps. Partial on the defined domain: `quou`,
//! `quos`, `remu`, `rems`. Opaque, naming the instruction: floating point,
//! booleans, MAC16, special and user registers, windowed-exception and
//! cache instructions, `s32c1i`, `clamps`, `nsa`, `rotw`, `movsp`.

use crate::analysis::{Block, InstructionRecord};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, RegisterSlice, SelectCondition, Value,
    opaque,
};
use crate::xtensa::{Insn, Op};

pub(crate) const SAR: &str = "xt_sar";
pub(crate) const A: [&str; 16] = [
    "xt_a0", "xt_a1", "xt_a2", "xt_a3", "xt_a4", "xt_a5", "xt_a6", "xt_a7", "xt_a8", "xt_a9",
    "xt_a10", "xt_a11", "xt_a12", "xt_a13", "xt_a14", "xt_a15",
];

/// The function-level convention of an image.
pub(crate) fn convention(architecture: &str) -> CallConvention {
    if architecture == crate::xtensa::CALL0_ARCHITECTURE {
        CallConvention::XtensaCall0
    } else {
        CallConvention::XtensaWindowed
    }
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1 << bits) - 1)
    };
    Value::Constant { value, bits }
}

fn c32(value: i64) -> Value {
    constant(value as u64, 32)
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn b32(op: BinaryOp, left: Value, right: Value) -> Value {
    binary(op, left, right, 32)
}

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

fn reg(root: &str, bits: u8) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits,
        },
    }
}

fn read_loc(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn a(n: u8) -> Location {
    reg(A[usize::from(n & 15)], 32)
}

fn av(n: u8) -> Value {
    read_loc(a(n))
}

fn write(n: u8, value: Value) -> Effect {
    Effect::Write {
        destination: a(n),
        value,
        zero_extend_upper: false,
    }
}

fn select(predicate: MipsPredicate, left: Value, right: Value, yes: Value, no: Value) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(yes),
        when_false: Box::new(no),
        bits: 32,
    }
}

fn address(base: u8, displacement: i64) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: Some(RegisterSlice {
            root: A[usize::from(base & 15)].into(),
            low_bit: 0,
            bits: 32,
        }),
        index: None,
        index_signed: false,
        scale: 1,
        displacement,
        address_bits: 32,
        absolute: None,
        align_down: 0,
    })
}

fn absolute(at: u64) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: None,
        index: None,
        index_signed: false,
        scale: 1,
        displacement: 0,
        address_bits: 32,
        absolute: Some(at & 0xffff_ffff),
        align_down: 0,
    })
}

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

fn exact(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Exact, effects))
}

/// Lift every record of a block in order.
pub(crate) fn lift_block(block: &Block, convention: CallConvention) -> Vec<InstructionIr> {
    block
        .instructions
        .iter()
        .map(|record| {
            match crate::xtensa::record_instruction(record.address, &record.bytes.as_str())
                .filter(|_| record.flow != "invalid")
            {
                Some(instruction) => lift(record, &instruction, convention),
                None => opaque(record, "invalid or unrecognized Xtensa instruction bytes"),
            }
        })
        .collect()
}

fn lift(
    record: &InstructionRecord,
    instruction: &Insn,
    convention: CallConvention,
) -> InstructionIr {
    let (status, effects) =
        lift_one(record.address, instruction, convention).unwrap_or_else(|| {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: format!("Xtensa {} is not modelled", instruction.mnemonic),
                }],
            )
        });
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

fn lift_one(pc: u64, instruction: &Insn, convention: CallConvention) -> Lifted {
    let ops = instruction.operands();
    let r = |index: usize| match ops.get(index) {
        Some(Op::A(n)) => Some(*n),
        _ => None,
    };
    let imm = |index: usize| match ops.get(index) {
        Some(Op::Imm(v)) => Some(*v),
        _ => None,
    };
    let m = instruction.mnemonic.trim_end_matches(".n");
    let next = (pc + u64::from(instruction.len)) & 0xffff_ffff;
    use BinaryOp::*;
    let rrr = |op: BinaryOp| exact(vec![write(r(0)?, b32(op, av(r(1)?), av(r(2)?)))]);
    match m {
        "nop" | "memw" | "isync" | "dsync" | "esync" | "rsync" | "extw" | "excw" => {
            exact(vec![Effect::Nop])
        }
        "add" => rrr(Add),
        "sub" => rrr(Subtract),
        "and" => rrr(And),
        "or" => rrr(Or),
        "xor" => rrr(Xor),
        "mull" => rrr(Multiply),
        "addx2" | "addx4" | "addx8" | "subx2" | "subx4" | "subx8" => {
            let shift = i64::from(m.as_bytes()[4] - b'0').trailing_zeros();
            let scaled = b32(ShiftLeft, av(r(1)?), c32(i64::from(shift)));
            let op = if m.starts_with("add") { Add } else { Subtract };
            exact(vec![write(r(0)?, b32(op, scaled, av(r(2)?)))])
        }
        "mov" => exact(vec![write(r(0)?, av(r(1)?))]),
        "neg" => exact(vec![write(r(0)?, b32(Subtract, c32(0), av(r(1)?)))]),
        "abs" => {
            let value = av(r(1)?);
            exact(vec![write(
                r(0)?,
                select(
                    MipsPredicate::Lt,
                    value.clone(),
                    c32(0),
                    b32(Subtract, c32(0), value.clone()),
                    value,
                ),
            )])
        }
        "movi" => exact(vec![write(r(0)?, c32(imm(1)?))]),
        "addi" | "addmi" => exact(vec![write(r(0)?, b32(Add, av(r(1)?), c32(imm(2)?)))]),
        "slli" => exact(vec![write(
            r(0)?,
            b32(ShiftLeft, av(r(1)?), c32(imm(2)? & 31)),
        )]),
        "srli" => exact(vec![write(
            r(0)?,
            b32(ShiftRight, av(r(1)?), c32(imm(2)? & 15)),
        )]),
        "srai" => exact(vec![write(
            r(0)?,
            b32(ShiftArithmeticRight, av(r(1)?), c32(imm(2)? & 31)),
        )]),
        "extui" => {
            let (shift, width) = (imm(2)?, imm(3)?);
            let mask = if width >= 32 {
                u32::MAX
            } else {
                (1u32 << width) - 1
            };
            exact(vec![write(
                r(0)?,
                b32(
                    And,
                    b32(ShiftRight, av(r(1)?), c32(shift & 31)),
                    c32(i64::from(mask)),
                ),
            )])
        }
        // Shift amount register.
        "ssr" => exact(vec![Effect::Write {
            destination: reg(SAR, 32),
            value: b32(And, av(r(0)?), c32(31)),
            zero_extend_upper: false,
        }]),
        "ssl" => exact(vec![Effect::Write {
            destination: reg(SAR, 32),
            value: b32(Subtract, c32(32), b32(And, av(r(0)?), c32(31))),
            zero_extend_upper: false,
        }]),
        "ssai" => exact(vec![Effect::Write {
            destination: reg(SAR, 32),
            value: c32(imm(0)? & 31),
            zero_extend_upper: false,
        }]),
        "ssa8l" => exact(vec![Effect::Write {
            destination: reg(SAR, 32),
            value: b32(ShiftLeft, b32(And, av(r(0)?), c32(3)), c32(3)),
            zero_extend_upper: false,
        }]),
        // Funnel shifts through SAR on 64-bit values.
        "sll" | "srl" | "sra" | "src" => {
            let sar = extend(read_loc(reg(SAR, 32)), 64, false);
            let value = match m {
                "sll" => binary(
                    ShiftLeft,
                    extend(av(r(1)?), 64, false),
                    binary(Subtract, constant(32, 64), sar, 64),
                    64,
                ),
                "srl" => binary(ShiftRight, extend(av(r(1)?), 64, false), sar, 64),
                "sra" => binary(ShiftArithmeticRight, extend(av(r(1)?), 64, true), sar, 64),
                _ => binary(
                    ShiftRight,
                    binary(
                        Or,
                        binary(
                            ShiftLeft,
                            extend(av(r(1)?), 64, false),
                            constant(32, 64),
                            64,
                        ),
                        extend(av(r(2)?), 64, false),
                        64,
                    ),
                    sar,
                    64,
                ),
            };
            exact(vec![write(r(0)?, value)])
        }
        "min" | "max" | "minu" | "maxu" => {
            let (x, y) = (av(r(1)?), av(r(2)?));
            let predicate = if m.ends_with('u') {
                MipsPredicate::Ltu
            } else {
                MipsPredicate::Lt
            };
            let value = if m.starts_with("min") {
                select(predicate, x.clone(), y.clone(), x, y)
            } else {
                select(predicate, x.clone(), y.clone(), y, x)
            };
            exact(vec![write(r(0)?, value)])
        }
        "moveqz" | "movnez" | "movltz" | "movgez" => {
            let predicate = match m {
                "moveqz" => MipsPredicate::Eq,
                "movnez" => MipsPredicate::Ne,
                "movltz" => MipsPredicate::Lt,
                _ => MipsPredicate::Ge,
            };
            let d = r(0)?;
            exact(vec![write(
                d,
                select(predicate, av(r(2)?), c32(0), av(r(1)?), av(d)),
            )])
        }
        "sext" => {
            let bit = imm(2)?;
            let shift = c32(31 - bit);
            exact(vec![write(
                r(0)?,
                b32(
                    ShiftArithmeticRight,
                    b32(ShiftLeft, av(r(1)?), shift.clone()),
                    shift,
                ),
            )])
        }
        "nsau" => exact(vec![write(
            r(0)?,
            Value::CountLeadingZeros {
                value: Box::new(av(r(1)?)),
                bits: 32,
            },
        )]),
        "mul16u" | "mul16s" => {
            let signed = m == "mul16s";
            let half = |n: u8| extend(read_loc(reg(A[usize::from(n & 15)], 16)), 32, signed);
            exact(vec![write(r(0)?, b32(Multiply, half(r(1)?), half(r(2)?)))])
        }
        "muluh" | "mulsh" => {
            let signed = m == "mulsh";
            let product = binary(
                Multiply,
                extend(av(r(1)?), 64, signed),
                extend(av(r(2)?), 64, signed),
                64,
            );
            exact(vec![write(
                r(0)?,
                binary(ShiftRight, product, constant(32, 64), 64),
            )])
        }
        "quou" | "quos" | "remu" | "rems" => Some((
            LiftStatus::Partial,
            vec![write(
                r(0)?,
                Value::MipsDivide {
                    left: Box::new(av(r(1)?)),
                    right: Box::new(av(r(2)?)),
                    signed: m.ends_with('s'),
                    remainder: m.starts_with("rem"),
                },
            )],
        )),
        "l8ui" | "l16ui" | "l16si" | "l32i" | "l32ai" => {
            let bits = match m {
                "l8ui" => 8,
                "l16ui" | "l16si" => 16,
                _ => 32,
            };
            let value = read_loc(Location::Memory {
                address: address(r(1)?, imm(2)?),
                bits,
            });
            let value = if bits < 32 {
                extend(value, 32, m == "l16si")
            } else {
                value
            };
            exact(vec![write(r(0)?, value)])
        }
        "s8i" | "s16i" | "s32i" | "s32ri" => {
            let bits = match m {
                "s8i" => 8,
                "s16i" => 16,
                _ => 32,
            };
            let source = read_loc(reg(A[usize::from(r(0)? & 15)], bits as u8));
            exact(vec![Effect::Write {
                destination: Location::Memory {
                    address: address(r(1)?, imm(2)?),
                    bits,
                },
                value: source,
                zero_extend_upper: false,
            }])
        }
        "l32r" => {
            let literal = instruction.literal?;
            exact(vec![write(
                r(0)?,
                read_loc(Location::Memory {
                    address: absolute(literal),
                    bits: 32,
                }),
            )])
        }
        "entry" => exact(vec![write(r(0)?, b32(Subtract, av(r(0)?), c32(imm(1)?)))]),
        // Branches.
        "beq" | "bne" | "blt" | "bge" | "bltu" | "bgeu" | "beqi" | "bnei" | "blti" | "bgei"
        | "bltui" | "bgeui" | "beqz" | "bnez" | "bltz" | "bgez" | "bany" | "bnone" | "ball"
        | "bnall" | "bbc" | "bbs" | "bbci" | "bbsi" => {
            let target = instruction.target?;
            let s = av(r(0)?);
            let second = || -> Option<Value> {
                match ops.get(1)? {
                    Op::A(n) => Some(av(*n)),
                    Op::Imm(v) => Some(c32(*v)),
                    _ => None,
                }
            };
            use MipsPredicate::*;
            let (predicate, left, right) = match m {
                "beq" | "beqi" => (Eq, s, second()?),
                "bne" | "bnei" => (Ne, s, second()?),
                "blt" | "blti" => (Lt, s, second()?),
                "bge" | "bgei" => (Ge, s, second()?),
                "bltu" | "bltui" => (Ltu, s, second()?),
                "bgeu" | "bgeui" => (Geu, s, second()?),
                "beqz" => (Eq, s, c32(0)),
                "bnez" => (Ne, s, c32(0)),
                "bltz" => (Lt, s, c32(0)),
                "bgez" => (Ge, s, c32(0)),
                "bany" => (Ne, b32(And, s, second()?), c32(0)),
                "bnone" => (Eq, b32(And, s, second()?), c32(0)),
                "ball" | "bnall" => {
                    let mask = second()?;
                    (
                        if m == "ball" { Eq } else { Ne },
                        b32(And, b32(Xor, s, c32(-1)), mask),
                        c32(0),
                    )
                }
                _ => {
                    let bit = match ops.get(1)? {
                        Op::A(n) => b32(ShiftLeft, c32(1), b32(And, av(*n), c32(31))),
                        Op::Imm(v) => c32(1 << (v & 31)),
                        _ => return None,
                    };
                    (
                        if m.starts_with("bbc") { Eq } else { Ne },
                        b32(And, s, bit),
                        c32(0),
                    )
                }
            };
            exact(vec![Effect::RiscvBranch {
                target,
                predicate,
                left,
                right: Box::new(right),
            }])
        }
        "j" => exact(vec![Effect::Branch {
            target: ControlTarget::Direct {
                address: instruction.target?,
            },
            condition: None,
        }]),
        "jx" => exact(vec![Effect::Branch {
            target: ControlTarget::Indirect { value: av(r(0)?) },
            condition: None,
        }]),
        "call0" | "call4" | "call8" | "call12" | "callx0" | "callx4" | "callx8" | "callx12" => {
            let call = match instruction.window {
                4 => CallConvention::XtensaCall4,
                8 => CallConvention::XtensaCall8,
                12 => CallConvention::XtensaCall12,
                _ => CallConvention::XtensaCall0,
            };
            // A call of the other ABI than the image's is not modelled.
            if (call == CallConvention::XtensaCall0) != (convention == CallConvention::XtensaCall0)
            {
                return None;
            }
            let target = match instruction.target {
                Some(address) if m.starts_with("call") && !m.starts_with("callx") => {
                    ControlTarget::Direct { address }
                }
                _ => ControlTarget::Indirect { value: av(r(0)?) },
            };
            Some((
                LiftStatus::Partial,
                vec![Effect::AbiCall {
                    target,
                    convention: call,
                    link_address: Some(next),
                    go_evidence: None,
                }],
            ))
        }
        "ret" if convention == CallConvention::XtensaCall0 => {
            exact(vec![Effect::RegisterReturn { target: av(0) }])
        }
        // The window return: the target's high two bits are the caller's.
        "retw" if convention == CallConvention::XtensaWindowed => {
            exact(vec![Effect::RegisterReturn {
                target: b32(
                    Or,
                    b32(And, av(0), c32(0x3fff_ffff)),
                    c32((pc & 0xc000_0000) as i64),
                ),
            }])
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(address: u64, bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn lift_bytes(bytes: &[u8], convention: CallConvention) -> InstructionIr {
        let block = Block {
            start: 0x4000_0000,
            instructions: vec![record(0x4000_0000, bytes)],
            successors: smallvec::SmallVec::new(),
        };
        lift_block(&block, convention).remove(0)
    }

    #[test]
    fn entry_calls_and_returns_follow_the_abi() {
        // entry a1, 32
        let lifted = lift_bytes(&[0x36, 0x41, 0x00], CallConvention::XtensaWindowed);
        assert_eq!(
            lifted.effects,
            [write(1, b32(BinaryOp::Subtract, av(1), c32(32)))]
        );
        // retw.n
        let lifted = lift_bytes(&[0x1d, 0xf0], CallConvention::XtensaWindowed);
        assert!(matches!(
            lifted.effects[..],
            [Effect::RegisterReturn { .. }]
        ));
        // ret.n under call0
        let lifted = lift_bytes(&[0x0d, 0xf0], CallConvention::XtensaCall0);
        assert!(matches!(
            lifted.effects[..],
            [Effect::RegisterReturn { .. }]
        ));
        // add.n a2, a3, a4
        let lifted = lift_bytes(&[0x4a, 0x23], CallConvention::XtensaCall0);
        assert_eq!(lifted.status, LiftStatus::Exact);
        assert_eq!(lifted.effects, [write(2, b32(BinaryOp::Add, av(3), av(4)))]);
    }
}
