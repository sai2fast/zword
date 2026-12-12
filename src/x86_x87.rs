//! x86-64 x87 FPU lifting for IR schema 51 (`X86_AVX512_X87_IR_SCHEMA_VERSION`).
//!
//! Models the x87 register stack (`st0` through `st7`) as 64-bit IEEE-754
//! double slots with simultaneous per-instruction push/pop/exchange updates,
//! plus 80-bit extended memory loads/stores via [`X86IntrinsicOp::X87Load80`]
//! and [`X86IntrinsicOp::X87Store80`],
//! integer loads/stores (`fild`/`fist`/`fistp`/`fisttp`), scalar arithmetic,
//! `fabs`/`fchs`/`fsqrt`/`fxch`, `fucomi`/`fucomip`/`fcomi`/`fcomip` EFLAGS
//! comparisons, and `fnstcw`/`fstcw`/`fldcw` (`x87_cw`). Any unmodeled x87
//! instruction returns `None` so it remains conservatively `Opaque`.

use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind, Register};

use super::x86_intrinsic::{X86IntrinsicOp, X87ArithOp};
use super::{
    BinaryOp, Effect, Location, RegisterSlice, Value, X86FloatOp, binary,
    effective_address_with_absolute, read,
};

const ST_ROOTS: [&str; 8] = ["st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7"];

/// Fast byte pre-filter: x87 encodings begin with `0xd8..=0xdf` (optionally
/// preceded by segment/address/wait prefixes) or `0x9b` (`fwait`).
pub(super) fn candidate(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .take(4)
        .any(|&b| matches!(b, 0xd8..=0xdf | 0x9b))
}

fn st_slice(index: usize) -> RegisterSlice {
    RegisterSlice {
        root: ST_ROOTS[index].into(),
        low_bit: 0,
        bits: 64,
    }
}

fn st_loc(index: usize) -> Location {
    Location::Register {
        slice: st_slice(index),
    }
}

fn read_st(index: usize) -> Value {
    read(st_loc(index))
}

fn write_st(index: usize, value: Value) -> Effect {
    Effect::Write {
        destination: st_loc(index),
        value,
        zero_extend_upper: false,
    }
}

fn cw_loc() -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: "x87_cw".into(),
            low_bit: 0,
            bits: 16,
        },
    }
}

fn st_index(reg: Register) -> Option<usize> {
    match reg {
        Register::ST0 => Some(0),
        Register::ST1 => Some(1),
        Register::ST2 => Some(2),
        Register::ST3 => Some(3),
        Register::ST4 => Some(4),
        Register::ST5 => Some(5),
        Register::ST6 => Some(6),
        Register::ST7 => Some(7),
        _ => None,
    }
}

fn intrinsic(op: X86IntrinsicOp, operands: Vec<Value>) -> Value {
    Value::X86Intrinsic { op, operands }
}

fn mem_loc_at(instruction: &Instruction, bits: u16, disp_delta: i64) -> Option<Location> {
    let mut parts = effective_address_with_absolute(instruction, true)?.into_parts();
    if disp_delta != 0 {
        if let Some(abs) = parts.absolute {
            parts.absolute = Some(abs.checked_add_signed(disp_delta)?);
        } else {
            parts.displacement = parts.displacement.checked_add(disp_delta)?;
        }
    }
    Some(Location::Memory {
        address: super::EffectiveAddress::from(parts),
        bits,
    })
}

fn push_effects(new_top: Value) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(8);
    effects.push(write_st(0, new_top));
    for i in 1..8 {
        effects.push(write_st(i, read_st(i - 1)));
    }
    effects
}

fn pop_effects(override_slot: Option<(usize, Value)>) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(7);
    for k in 0..7 {
        let val = match &override_slot {
            Some((slot, value)) if *slot == k => value.clone(),
            _ => read_st(k + 1),
        };
        effects.push(write_st(k, val));
    }
    effects
}

fn read_fp_memory(instruction: &Instruction) -> Option<Value> {
    match instruction.memory_size() {
        MemorySize::Float32 => Some(intrinsic(
            X86IntrinsicOp::X87FromF32,
            vec![read(mem_loc_at(instruction, 32, 0)?)],
        )),
        MemorySize::Float64 => Some(read(mem_loc_at(instruction, 64, 0)?)),
        MemorySize::Float80 => Some(intrinsic(
            X86IntrinsicOp::X87Load80,
            vec![read(mem_loc_at(instruction, 80, 0)?)],
        )),
        _ => None,
    }
}

fn read_int_memory_as_f64(instruction: &Instruction) -> Option<Value> {
    let raw = match instruction.memory_size() {
        MemorySize::Int16 => Value::Extend {
            value: Box::new(read(mem_loc_at(instruction, 16, 0)?)),
            bits: 64,
            signed: true,
        },
        MemorySize::Int32 => Value::Extend {
            value: Box::new(read(mem_loc_at(instruction, 32, 0)?)),
            bits: 64,
            signed: true,
        },
        MemorySize::Int64 => read(mem_loc_at(instruction, 64, 0)?),
        _ => return None,
    };
    Some(intrinsic(X86IntrinsicOp::X87FromInt, vec![raw]))
}

fn write_fp_memory(instruction: &Instruction, val: Value) -> Option<Vec<Effect>> {
    match instruction.memory_size() {
        MemorySize::Float32 => Some(vec![Effect::Write {
            destination: mem_loc_at(instruction, 32, 0)?,
            value: intrinsic(X86IntrinsicOp::X87ToF32, vec![val]),
            zero_extend_upper: false,
        }]),
        MemorySize::Float64 => Some(vec![Effect::Write {
            destination: mem_loc_at(instruction, 64, 0)?,
            value: val,
            zero_extend_upper: false,
        }]),
        MemorySize::Float80 => Some(vec![Effect::Write {
            destination: mem_loc_at(instruction, 80, 0)?,
            value: intrinsic(X86IntrinsicOp::X87Store80, vec![val]),
            zero_extend_upper: false,
        }]),
        _ => None,
    }
}

fn write_int_memory(instruction: &Instruction, val: Value, truncate: bool) -> Option<Vec<Effect>> {
    let bits: u8 = match instruction.memory_size() {
        MemorySize::Int16 => 16,
        MemorySize::Int32 => 32,
        MemorySize::Int64 => 64,
        _ => return None,
    };
    let operands = if truncate {
        vec![val]
    } else {
        vec![val, read(cw_loc())]
    };
    let converted = intrinsic(X86IntrinsicOp::X87ToInt { truncate, bits }, operands);
    Some(vec![Effect::Write {
        destination: mem_loc_at(instruction, u16::from(bits), 0)?,
        value: converted,
        zero_extend_upper: false,
    }])
}

fn lift_arith(
    instruction: &Instruction,
    op: X87ArithOp,
    reverse: bool,
    pop: bool,
    from_int_mem: bool,
) -> Option<Vec<Effect>> {
    let apply = |a: Value, b: Value| {
        let (lhs, rhs) = if reverse { (b, a) } else { (a, b) };
        intrinsic(X86IntrinsicOp::X87Arith { arith: op }, vec![lhs, rhs])
    };
    match instruction.op_count() {
        0 if pop => {
            let res = apply(read_st(1), read_st(0));
            Some(pop_effects(Some((0, res))))
        }
        1 if instruction.op0_kind() == OpKind::Memory && !pop => {
            let rhs = if from_int_mem {
                read_int_memory_as_f64(instruction)?
            } else {
                read_fp_memory(instruction)?
            };
            Some(vec![write_st(0, apply(read_st(0), rhs))])
        }
        2 if !from_int_mem
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register =>
        {
            let dst = st_index(instruction.op0_register())?;
            let src = st_index(instruction.op1_register())?;
            let res = apply(read_st(dst), read_st(src));
            if pop {
                if dst == 0 || src != 0 {
                    return None;
                }
                Some(pop_effects(Some((dst - 1, res))))
            } else {
                Some(vec![write_st(dst, res)])
            }
        }
        _ => None,
    }
}

/// Lift one basic x87 instruction under IR schema 51, or return `None` to leave
/// unmodeled x87 instructions conservatively `Opaque`.
pub(super) fn lift(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    match instruction.mnemonic() {
        Fnop | Wait => Some(vec![Effect::Nop]),
        Fldz => Some(push_effects(Value::Constant {
            value: 0.0_f64.to_bits(),
            bits: 64,
        })),
        Fld1 => Some(push_effects(Value::Constant {
            value: 1.0_f64.to_bits(),
            bits: 64,
        })),
        Fldl2t => Some(push_effects(Value::Constant {
            value: std::f64::consts::LOG2_10.to_bits(),
            bits: 64,
        })),
        Fldl2e => Some(push_effects(Value::Constant {
            value: std::f64::consts::LOG2_E.to_bits(),
            bits: 64,
        })),
        Fldpi => Some(push_effects(Value::Constant {
            value: std::f64::consts::PI.to_bits(),
            bits: 64,
        })),
        Fldlg2 => Some(push_effects(Value::Constant {
            value: std::f64::consts::LOG10_2.to_bits(),
            bits: 64,
        })),
        Fldln2 => Some(push_effects(Value::Constant {
            value: std::f64::consts::LN_2.to_bits(),
            bits: 64,
        })),
        Fld if instruction.op_count() == 1 => match instruction.op0_kind() {
            OpKind::Memory => Some(push_effects(read_fp_memory(instruction)?)),
            OpKind::Register => {
                let src = st_index(instruction.op0_register())?;
                Some(push_effects(read_st(src)))
            }
            _ => None,
        },
        Fild if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Memory => {
            Some(push_effects(read_int_memory_as_f64(instruction)?))
        }
        Fst if instruction.op_count() == 1 => match instruction.op0_kind() {
            OpKind::Memory => {
                if instruction.memory_size() == MemorySize::Float80 {
                    return None;
                }
                write_fp_memory(instruction, read_st(0))
            }
            OpKind::Register => {
                let dst = st_index(instruction.op0_register())?;
                Some(vec![write_st(dst, read_st(0))])
            }
            _ => None,
        },
        Fstp if instruction.op_count() == 1 => match instruction.op0_kind() {
            OpKind::Memory => {
                let mut effects = write_fp_memory(instruction, read_st(0))?;
                effects.extend(pop_effects(None));
                Some(effects)
            }
            OpKind::Register => {
                let dst = st_index(instruction.op0_register())?;
                if dst == 0 {
                    Some(pop_effects(None))
                } else {
                    Some(pop_effects(Some((dst - 1, read_st(0)))))
                }
            }
            _ => None,
        },
        Fist if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Memory => {
            write_int_memory(instruction, read_st(0), false)
        }
        Fistp | Fisttp
            if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Memory =>
        {
            let truncate = instruction.mnemonic() == Fisttp;
            let mut effects = write_int_memory(instruction, read_st(0), truncate)?;
            effects.extend(pop_effects(None));
            Some(effects)
        }
        Fabs => Some(vec![write_st(
            0,
            binary(
                BinaryOp::And,
                read_st(0),
                Value::Constant {
                    value: 0x7fff_ffff_ffff_ffff,
                    bits: 64,
                },
                64,
            ),
        )]),
        Fchs => Some(vec![write_st(
            0,
            binary(
                BinaryOp::Xor,
                read_st(0),
                Value::Constant {
                    value: 0x8000_0000_0000_0000,
                    bits: 64,
                },
                64,
            ),
        )]),
        Fsqrt => Some(vec![write_st(
            0,
            intrinsic(
                X86IntrinsicOp::X87Arith {
                    arith: X87ArithOp::SquareRoot,
                },
                vec![read_st(0)],
            ),
        )]),
        Fxch => {
            let idx = match instruction.op_count() {
                0 => 1,
                1 if instruction.op0_kind() == OpKind::Register => {
                    st_index(instruction.op0_register())?
                }
                _ => return None,
            };
            if idx == 0 {
                return Some(vec![Effect::Nop]);
            }
            Some(vec![write_st(0, read_st(idx)), write_st(idx, read_st(0))])
        }
        Fadd => lift_arith(instruction, X87ArithOp::Add, false, false, false),
        Faddp => lift_arith(instruction, X87ArithOp::Add, false, true, false),
        Fiadd => lift_arith(instruction, X87ArithOp::Add, false, false, true),
        Fsub => lift_arith(instruction, X87ArithOp::Subtract, false, false, false),
        Fsubp => lift_arith(instruction, X87ArithOp::Subtract, false, true, false),
        Fisub => lift_arith(instruction, X87ArithOp::Subtract, false, false, true),
        Fsubr => lift_arith(instruction, X87ArithOp::Subtract, true, false, false),
        Fsubrp => lift_arith(instruction, X87ArithOp::Subtract, true, true, false),
        Fisubr => lift_arith(instruction, X87ArithOp::Subtract, true, false, true),
        Fmul => lift_arith(instruction, X87ArithOp::Multiply, false, false, false),
        Fmulp => lift_arith(instruction, X87ArithOp::Multiply, false, true, false),
        Fimul => lift_arith(instruction, X87ArithOp::Multiply, false, false, true),
        Fdiv => lift_arith(instruction, X87ArithOp::Divide, false, false, false),
        Fdivp => lift_arith(instruction, X87ArithOp::Divide, false, true, false),
        Fidiv => lift_arith(instruction, X87ArithOp::Divide, false, false, true),
        Fdivr => lift_arith(instruction, X87ArithOp::Divide, true, false, false),
        Fdivrp => lift_arith(instruction, X87ArithOp::Divide, true, true, false),
        Fidivr => lift_arith(instruction, X87ArithOp::Divide, true, false, true),
        Fucomi | Fucomip | Fcomi | Fcomip
            if instruction.op_count() == 2
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Register =>
        {
            if st_index(instruction.op0_register())? != 0 {
                return None;
            }
            let rhs = st_index(instruction.op1_register())?;
            let op = match instruction.mnemonic() {
                Fcomi | Fcomip => X86FloatOp::CompareOrdered,
                _ => X86FloatOp::CompareUnordered,
            };
            let mut effects = vec![Effect::X86Float {
                op,
                bits: 64,
                integer_bits: None,
                register: st_slice(0),
                source: read_st(rhs),
            }];
            if matches!(instruction.mnemonic(), Fucomip | Fcomip) {
                effects.extend(pop_effects(None));
            }
            Some(effects)
        }
        Fnstcw | Fstcw
            if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Memory =>
        {
            Some(vec![Effect::Write {
                destination: mem_loc_at(instruction, 16, 0)?,
                value: read(cw_loc()),
                zero_extend_upper: false,
            }])
        }
        Fldcw if instruction.op_count() == 1 && instruction.op0_kind() == OpKind::Memory => {
            Some(vec![Effect::Write {
                destination: cw_loc(),
                value: read(mem_loc_at(instruction, 16, 0)?),
                zero_extend_upper: false,
            }])
        }
        _ => None,
    }
}
