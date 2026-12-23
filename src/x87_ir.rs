//! x87 instructions as values in fixed slots (Delphi images only).
//!
//! `decompile::x87_values` finds how deep the register stack is at every
//! instruction, so ST(i) is one of the pseudo-registers `fp0` to `fp7`, `fp0`
//! being the deepest. An instruction then reads and writes those as it would
//! any register: this file gives its effects.

use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind, Register};

use super::{effective_address, register_slice};
use crate::ir::{
    Effect, Location, RegisterSlice, Value, X87_CONTROL, X87_SLOTS, X87_STATUS, X87Format, X87Op,
    X87Operand,
};
use crate::x87_stack::{StackEffect, st_index};

/// The effects of `instruction` when `depth` slots are in use before it and
/// the control word says to round toward zero or not. `numbers` are the
/// bytes of the constants in the code section, by address.
/// `None` when it needs a slot outside the eight, or only its effect on the
/// stack is known: what it reads would then be missing from the text.
pub(super) fn lift(
    instruction: &Instruction,
    depth: u8,
    truncate: bool,
    effect: StackEffect,
    numbers: &[(u64, Vec<u8>)],
) -> Option<Vec<Effect>> {
    let stack = Stack {
        depth,
        truncate,
        numbers,
    };
    let after = Stack {
        depth: (depth + effect.pushes).checked_sub(effect.pops)?,
        truncate,
        numbers,
    };
    if effect.reads.max(effect.pops) > depth || after.depth > 8 {
        return None;
    }
    stack.modeled(instruction)
}

struct Stack<'a> {
    depth: u8,
    truncate: bool,
    numbers: &'a [(u64, Vec<u8>)],
}

impl Stack<'_> {
    fn slot(&self, index: i32) -> Option<Location> {
        let slot = i32::from(self.depth) - 1 - index;
        let root = *X87_SLOTS.get(usize::try_from(slot).ok()?)?;
        Some(Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: 80,
            },
        })
    }

    fn read(&self, index: i32) -> Option<X87Operand> {
        Some(X87Operand {
            format: X87Format::F80,
            value: read(self.slot(index)?),
        })
    }

    /// Operand `index`: a stack register, or a number in memory.
    fn operand(&self, instruction: &Instruction, index: u32) -> Option<X87Operand> {
        match instruction.op_kind(index) {
            OpKind::Register => self.read(i32::from(st_index(instruction.op_register(index))?)),
            OpKind::Memory => {
                let (location, format) = memory(instruction)?;
                if let Some(bytes) = self
                    .number(instruction)
                    .filter(|_| format != X87Format::F80)
                {
                    let mut value = [0; 8];
                    value.get_mut(..bytes.len())?.copy_from_slice(bytes);
                    return Some(X87Operand {
                        format,
                        value: Value::Constant {
                            value: u64::from_le_bytes(value),
                            bits: format.bits(),
                        },
                    });
                }
                Some(X87Operand {
                    format,
                    value: read(location),
                })
            }
            _ => None,
        }
    }

    /// The bytes of the constant the instruction reads in the code section.
    fn number(&self, instruction: &Instruction) -> Option<&[u8]> {
        let address = crate::x86_32_abi::number_operand(instruction)?;
        let (_, bytes) = self.numbers.iter().find(|(at, _)| *at == address)?;
        bytes.get(..instruction.memory_size().size())
    }

    fn modeled(&self, instruction: &Instruction) -> Option<Vec<Effect>> {
        use Mnemonic as M;
        let push = |op, operands| Some(vec![computed(op, operands, self.slot(-1)?)]);
        let unary = |op| Some(vec![computed(op, vec![self.read(0)?], self.slot(0)?)]);
        let status = || Location::Register {
            slice: RegisterSlice {
                root: X87_STATUS.into(),
                low_bit: 0,
                bits: 16,
            },
        };
        let number = |value| X87Operand {
            format: X87Format::I32,
            value: Value::Constant { value, bits: 32 },
        };
        let mnemonic = instruction.mnemonic();
        match mnemonic {
            M::Wait | M::Fnop | M::Fnclex | M::Fclex => Some(vec![Effect::Nop]),
            M::Fld
                if instruction.memory_size() == MemorySize::Float80
                    && let Some(bytes) = self.number(instruction) =>
            {
                let high = u16::from_le_bytes(bytes[8..10].try_into().ok()?);
                let number = X87Op::Number {
                    negative: high >> 15 != 0,
                    exponent: high & 0x7fff,
                    mantissa: u64::from_le_bytes(bytes[..8].try_into().ok()?),
                };
                push(number, vec![])
            }
            M::Fld | M::Fild => push(X87Op::Move, vec![self.operand(instruction, 0)?]),
            M::Fld1 => push(X87Op::Move, vec![number(1)]),
            M::Fldz => push(X87Op::Move, vec![number(0)]),
            M::Fldpi => push(X87Op::Pi, vec![]),
            M::Fldl2e => push(X87Op::Log2E, vec![]),
            M::Fldl2t => push(X87Op::Log2Ten, vec![]),
            M::Fldlg2 => push(X87Op::Log10Two, vec![]),
            M::Fldln2 => push(X87Op::LnTwo, vec![]),
            M::Fst | M::Fstp | M::Fist | M::Fistp => {
                let top = self.read(0)?;
                if instruction.op0_kind() == OpKind::Memory {
                    let (destination, format) = memory(instruction)?;
                    let integer =
                        matches!(format, X87Format::I16 | X87Format::I32 | X87Format::I64);
                    return Some(vec![Effect::X87 {
                        op: if self.truncate && integer {
                            X87Op::Truncate
                        } else {
                            X87Op::Move
                        },
                        operands: vec![top],
                        format,
                        destination,
                    }]);
                }
                match st_index(instruction.op0_register())? {
                    0 => Some(vec![Effect::Nop]),
                    index => Some(vec![write(self.slot(i32::from(index))?, top.value)]),
                }
            }
            M::Fxch => {
                let index = match instruction.op_count() {
                    2 => st_index(instruction.op1_register())?,
                    _ => 1,
                };
                let (top, other) = (self.slot(0)?, self.slot(i32::from(index))?);
                if index == 0 {
                    return Some(vec![Effect::Nop]);
                }
                Some(vec![
                    write(top.clone(), read(other.clone())),
                    write(other, read(top)),
                ])
            }
            M::Fadd
            | M::Faddp
            | M::Fiadd
            | M::Fsub
            | M::Fsubp
            | M::Fisub
            | M::Fsubr
            | M::Fsubrp
            | M::Fisubr
            | M::Fmul
            | M::Fmulp
            | M::Fimul
            | M::Fdiv
            | M::Fdivp
            | M::Fidiv
            | M::Fdivr
            | M::Fdivrp
            | M::Fidivr => {
                let (target, source) = if instruction.op_count() == 2 {
                    let target = i32::from(st_index(instruction.op0_register())?);
                    (target, self.operand(instruction, 1)?)
                } else if instruction.op_count() == 1 {
                    (0, self.operand(instruction, 0)?)
                } else {
                    (1, self.read(0)?)
                };
                let (left, right) = (self.read(target)?, source);
                let (op, reversed) = match mnemonic {
                    M::Fadd | M::Faddp | M::Fiadd => (X87Op::Add, false),
                    M::Fmul | M::Fmulp | M::Fimul => (X87Op::Multiply, false),
                    M::Fsub | M::Fsubp | M::Fisub => (X87Op::Subtract, false),
                    M::Fsubr | M::Fsubrp | M::Fisubr => (X87Op::Subtract, true),
                    M::Fdiv | M::Fdivp | M::Fidiv => (X87Op::Divide, false),
                    _ => (X87Op::Divide, true),
                };
                let operands = if reversed {
                    vec![right, left]
                } else {
                    vec![left, right]
                };
                Some(vec![computed(op, operands, self.slot(target)?)])
            }
            M::Fchs => unary(X87Op::Negate),
            M::Fabs => unary(X87Op::Absolute),
            M::Fsqrt => unary(X87Op::SquareRoot),
            M::F2xm1 => unary(X87Op::PowerMinusOne),
            M::Fsin | M::Fcos => {
                let op = if mnemonic == M::Fsin {
                    X87Op::Sine
                } else {
                    X87Op::Cosine
                };
                let top = self.read(0)?;
                Some(vec![
                    computed(X87Op::OutOfRange, vec![top.clone()], status()),
                    computed(op, vec![top], self.slot(0)?),
                ])
            }
            M::Fscale => Some(vec![computed(
                X87Op::Scale,
                vec![self.read(0)?, self.read(1)?],
                self.slot(0)?,
            )]),
            M::Frndint if self.truncate => unary(X87Op::Truncate),
            M::Frndint => unary(X87Op::RoundInteger),
            // The compares that trap on a NaN: the run-time library leaves
            // the invalid-operation exception unmasked.
            M::Fcom | M::Fcomp | M::Fcompp | M::Ficom | M::Ficomp | M::Ftst => {
                let other = match (mnemonic, instruction.op_count()) {
                    (M::Ftst, _) => number(0),
                    (_, 0) => self.read(1)?,
                    (_, count) => self.operand(instruction, count - 1)?,
                };
                Some(vec![computed(
                    X87Op::Compare,
                    vec![self.read(0)?, other],
                    status(),
                )])
            }
            M::Fnstcw | M::Fstcw | M::Fldcw => {
                let control = Location::Register {
                    slice: RegisterSlice {
                        root: X87_CONTROL.into(),
                        low_bit: 0,
                        bits: 16,
                    },
                };
                let word = Location::Memory {
                    address: address(instruction)?,
                    bits: 16,
                };
                Some(vec![if mnemonic == M::Fldcw {
                    write(control, read(word))
                } else {
                    write(word, read(control))
                }])
            }
            M::Fnstsw | M::Fstsw => {
                let destination = if instruction.op0_kind() == OpKind::Memory {
                    Location::Memory {
                        address: address(instruction)?,
                        bits: 16,
                    }
                } else {
                    Location::Register {
                        slice: register_slice(instruction.op0_register())?,
                    }
                };
                Some(vec![write(destination, read(status()))])
            }
            _ => None,
        }
    }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

/// `op` in extended precision; a compare gives the status word instead.
fn computed(op: X87Op, operands: Vec<X87Operand>, destination: Location) -> Effect {
    Effect::X87 {
        op,
        operands,
        format: X87Format::F80,
        destination,
    }
}

fn address(instruction: &Instruction) -> Option<super::EffectiveAddress> {
    if matches!(instruction.segment_prefix(), Register::FS | Register::GS) {
        return None;
    }
    effective_address(instruction, None)
}

/// The memory operand and the format of the number in it.
fn memory(instruction: &Instruction) -> Option<(Location, X87Format)> {
    let format = match instruction.memory_size() {
        MemorySize::Float32 => X87Format::F32,
        MemorySize::Float64 => X87Format::F64,
        MemorySize::Float80 => X87Format::F80,
        MemorySize::Int16 => X87Format::I16,
        MemorySize::Int32 => X87Format::I32,
        MemorySize::Int64 => X87Format::I64,
        _ => return None,
    };
    Some((
        Location::Memory {
            address: address(instruction)?,
            bits: format.bits(),
        },
        format,
    ))
}
